//! `cranelift-object` emitter and minimal in-process linker for `CodeSlab`.
//!
//! Emits the lowered Cranelift functions into a relocatable object (Mach-O on
//! macOS, ELF on Linux), extracts executable/read-only sections and internal
//! relocations, copies them into a sealed `CodeSlab`, and resolves all
//! relocations against the final slab address. Runtime helper calls go through
//! the `*mut ScriptVmCtx` vtable, so no external symbol relocations are needed.

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::sync::OnceLock;

use cranelift_codegen::Context;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::isa::{OwnedTargetIsa, TargetFrontendConfig};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_module::{Linkage, Module, default_libcall_names};
use cranelift_object::{ObjectBuilder, ObjectModule};
use object::read::{Object, ObjectSection, ObjectSymbol};
use object::{
    RelocationEncoding, RelocationFlags, RelocationKind, RelocationTarget, SectionKind,
    SymbolSection,
};

use crate::error::CompileError;

use super::codeslab::{CodeSlabError, CodeSlabResult};
use super::compiler::{ClifFunction, CompiledClifModule};
use super::verifier::verify_zero_traps;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageSection {
    Text,
    Rodata,
}

#[derive(Debug, Clone, Copy)]
struct SectionRef {
    section: ImageSection,
    offset: usize,
}

#[derive(Debug, Clone)]
struct ParsedReloc {
    place: SectionRef,
    target: SectionRef,
    kind: RelocationKind,
    encoding: RelocationEncoding,
    size: u8,
    addend: i64,
    implicit_addend: bool,
    flags: RelocationFlags,
}

/// Parsed, section-laid-out image of one emitted CLIF module.
#[derive(Debug, Clone)]
pub(crate) struct ObjectImage {
    text: Vec<u8>,
    rodata: Vec<u8>,
    rodata_offset: usize,
    entry_offset: usize,
    alignment: usize,
    relocs: Vec<ParsedReloc>,
}

impl ObjectImage {
    /// Alignment required for placing this image inside a slab.
    pub(crate) fn alignment(&self) -> usize {
        self.alignment
    }

    /// Total bytes reserved for this image (including trailing padding to
    /// `alignment`).
    pub(crate) fn allocation_size(&self) -> usize {
        let layout = self.rodata_offset.saturating_add(self.rodata.len());
        align_up(layout.max(1), self.alignment)
    }

    /// Copies the sections into `dst` (whose absolute base address is
    /// `dst_addr`), applies all internal relocations, and returns the main
    /// entry offset relative to `dst`.
    pub(crate) fn write_to(&self, dst: &mut [u8], dst_addr: usize) -> CodeSlabResult<usize> {
        let needed = self.rodata_offset.saturating_add(self.rodata.len());
        if dst.len() < needed {
            return Err(CodeSlabError::InvalidObject(format!(
                "slab region of {} bytes is too small for {needed}-byte image",
                dst.len()
            )));
        }
        dst[..self.text.len()].copy_from_slice(&self.text);
        dst[self.rodata_offset..self.rodata_offset + self.rodata.len()]
            .copy_from_slice(&self.rodata);

        let text_addr = dst_addr;
        let rodata_addr = dst_addr
            .checked_add(self.rodata_offset)
            .ok_or_else(|| CodeSlabError::InvalidObject("rodata address overflow".to_owned()))?;
        for reloc in &self.relocs {
            let place_off = self.image_offset(reloc.place);
            let target_off = self.image_offset(reloc.target);
            let place_addr = match reloc.place.section {
                ImageSection::Text => text_addr.checked_add(place_off),
                ImageSection::Rodata => rodata_addr.checked_add(reloc.place.offset),
            }
            .ok_or_else(|| CodeSlabError::InvalidObject("place address overflow".to_owned()))?;
            let target_addr = match reloc.target.section {
                ImageSection::Text => text_addr.checked_add(target_off),
                ImageSection::Rodata => rodata_addr.checked_add(reloc.target.offset),
            }
            .ok_or_else(|| CodeSlabError::InvalidObject("target address overflow".to_owned()))?;
            apply_relocation(dst, place_off, place_addr, target_addr, reloc)?;
        }
        Ok(self.entry_offset)
    }

    fn image_offset(&self, reference: SectionRef) -> usize {
        match reference.section {
            ImageSection::Text => reference.offset,
            ImageSection::Rodata => self.rodata_offset + reference.offset,
        }
    }
}

/// Emits and parses a `CompiledClifModule` into an [`ObjectImage`].
pub(crate) fn emit_object_image(module: &CompiledClifModule) -> CodeSlabResult<ObjectImage> {
    if module.functions.is_empty() {
        return Err(CodeSlabError::EmptyModule);
    }

    let isa = build_host_isa()?;
    let mut builder = ObjectBuilder::new(isa, "quorix_t1", default_libcall_names())
        .map_err(|err| CodeSlabError::Object(err.to_string()))?;
    builder.unwind_info(false);
    let mut object_module = ObjectModule::new(builder);

    let mut func_ids = Vec::with_capacity(module.functions.len());
    for (index, function) in module.functions.iter().enumerate() {
        verify_zero_traps(&function.function).map_err(|violation| {
            CodeSlabError::Compile(CompileError::new(
                1,
                1,
                0,
                format!(
                    "zero-trap verification failed for {}: {violation}",
                    function.name
                ),
                "jit",
            ))
        })?;
        let symbol = format!("quorix_t1_{index}");
        let id = object_module
            .declare_function(&symbol, Linkage::Local, &function.function.signature)
            .map_err(|err| CodeSlabError::Object(format!("declare failed: {err}")))?;
        if id.as_u32() != index as u32 {
            return Err(CodeSlabError::Object(format!(
                "unexpected function id {} for index {index}",
                id.as_u32()
            )));
        }
        func_ids.push(id);
    }

    let mut machine_trap_records = 0usize;
    for (index, function) in module.functions.iter().enumerate() {
        let mut check_ctx = Context::for_function(function.function.clone());
        let mut control_plane = ControlPlane::default();
        let compiled = check_ctx
            .compile(object_module.isa(), &mut control_plane)
            .map_err(|err| {
                CodeSlabError::Object(format!(
                    "Cranelift compilation failed for {}: {err:?}",
                    function.name
                ))
            })?;
        machine_trap_records += compiled.buffer.traps().len();
        if machine_trap_records > 0 {
            return Err(CodeSlabError::Compile(CompileError::new(
                1,
                1,
                0,
                format!(
                    "compiled machine code for {} contains {machine_trap_records} trap record(s)",
                    function.name
                ),
                "jit",
            )));
        }
        define_function(&mut object_module, func_ids[index], function)?;
    }

    let product = object_module.finish();
    let bytes = product
        .emit()
        .map_err(|err| CodeSlabError::Object(err.to_string()))?;
    parse_object(&bytes)
}

fn define_function(
    module: &mut ObjectModule,
    func_id: cranelift_module::FuncId,
    function: &ClifFunction,
) -> CodeSlabResult<()> {
    let mut context = module.make_context();
    context.func = function.function.clone();
    module
        .define_function(func_id, &mut context)
        .map_err(|err| CodeSlabError::Object(format!("define_function failed: {err}")))
}

static HOST_ISA: OnceLock<Result<OwnedTargetIsa, String>> = OnceLock::new();

pub(crate) fn host_object_target_config() -> CodeSlabResult<TargetFrontendConfig> {
    Ok(build_host_isa()?.frontend_config())
}

fn build_host_isa() -> CodeSlabResult<OwnedTargetIsa> {
    HOST_ISA
        .get_or_init(|| {
            let mut flag_builder = settings::builder();
            flag_builder
                .set("use_colocated_libcalls", "false")
                .map_err(|err| format!("Cranelift flag error: {err}"))?;
            // The default is no optimization at all.
            flag_builder
                .set("opt_level", "speed")
                .map_err(|err| format!("Cranelift flag error: {err}"))?;
            if cfg!(target_arch = "x86_64") {
                flag_builder
                    .set("is_pic", "true")
                    .map_err(|err| format!("Cranelift flag error: {err}"))?;
            }
            let isa_builder = cranelift_native::builder()
                .map_err(|message| format!("unsupported host ISA: {message}"))?;
            isa_builder
                .finish(settings::Flags::new(flag_builder))
                .map_err(|err| format!("failed to build host ISA: {err}"))
        })
        .clone()
        .map_err(CodeSlabError::Object)
}

fn parse_object(bytes: &[u8]) -> CodeSlabResult<ObjectImage> {
    let file = object::File::parse(bytes)
        .map_err(|err| CodeSlabError::InvalidObject(format!("parse failed: {err}")))?;

    let mut section_map: HashMap<usize, (ImageSection, usize)> = HashMap::new();
    let mut text = Vec::new();
    let mut rodata = Vec::new();
    let mut text_align = 1usize;
    let mut rodata_align = 1usize;

    for section in file.sections() {
        let slot = match section.kind() {
            SectionKind::Text => ImageSection::Text,
            SectionKind::ReadOnlyData | SectionKind::ReadOnlyString => ImageSection::Rodata,
            _ => continue,
        };
        let data = section
            .data()
            .map_err(|err| CodeSlabError::InvalidObject(format!("section data error: {err}")))?;
        let align = usize::try_from(section.align()).unwrap_or(1).max(1);
        let target = match slot {
            ImageSection::Text => {
                text_align = text_align.max(align);
                &mut text
            }
            ImageSection::Rodata => {
                rodata_align = rodata_align.max(align);
                &mut rodata
            }
        };
        let base = align_vec(target, align);
        target.resize(base + data.len(), 0);
        target[base..base + data.len()].copy_from_slice(data);
        section_map.insert(section.index().0, (slot, base));
    }

    let mut entry_offset = None;
    for symbol in file.symbols() {
        let name = symbol.name().unwrap_or("");
        if name == "quorix_t1_0" || name == "_quorix_t1_0" {
            let reference = resolve_symbol(symbol, &section_map)?;
            if reference.section != ImageSection::Text {
                return Err(CodeSlabError::InvalidObject(
                    "main entry symbol is not in a text section".to_owned(),
                ));
            }
            entry_offset = Some(reference.offset);
            break;
        }
    }
    let entry_offset = entry_offset
        .ok_or_else(|| CodeSlabError::InvalidObject("main entry symbol not found".to_owned()))?;

    let mut relocs = Vec::new();
    for section in file.sections() {
        let Some(&(slot, base)) = section_map.get(&section.index().0) else {
            continue;
        };
        for (offset, reloc) in section.relocations() {
            if let Some(subtractor) = reloc.subtractor() {
                return Err(CodeSlabError::UnsupportedRelocation(format!(
                    "subtractor relocation target {subtractor:?} is unsupported"
                )));
            }
            let place_offset = base
                .checked_add(usize::try_from(offset).map_err(|_| {
                    CodeSlabError::InvalidObject("relocation offset overflow".to_owned())
                })?)
                .ok_or_else(|| {
                    CodeSlabError::InvalidObject("relocation place overflow".to_owned())
                })?;
            let target = resolve_relocation_target(&file, reloc.target(), &section_map)?;
            relocs.push(ParsedReloc {
                place: SectionRef {
                    section: slot,
                    offset: place_offset,
                },
                target,
                kind: reloc.kind(),
                encoding: reloc.encoding(),
                size: reloc.size(),
                addend: reloc.addend(),
                implicit_addend: reloc.has_implicit_addend(),
                flags: reloc.flags(),
            });
        }
    }

    let rodata_offset = align_up(text.len(), rodata_align);
    let alignment = 16usize.max(text_align).max(rodata_align);
    Ok(ObjectImage {
        text,
        rodata,
        rodata_offset,
        entry_offset,
        alignment,
        relocs,
    })
}

fn resolve_relocation_target(
    file: &object::File<'_>,
    target: RelocationTarget,
    section_map: &HashMap<usize, (ImageSection, usize)>,
) -> CodeSlabResult<SectionRef> {
    match target {
        RelocationTarget::Symbol(index) => {
            let symbol = file.symbol_by_index(index).map_err(|err| {
                CodeSlabError::InvalidObject(format!("symbol lookup failed: {err}"))
            })?;
            resolve_symbol(symbol, section_map)
        }
        RelocationTarget::Section(index) => {
            let (section, base) = section_map.get(&index.0).copied().ok_or_else(|| {
                CodeSlabError::InvalidObject(format!(
                    "relocation targets unmapped section {}",
                    index.0
                ))
            })?;
            Ok(SectionRef {
                section,
                offset: base,
            })
        }
        RelocationTarget::Absolute => Err(CodeSlabError::UnsupportedRelocation(
            "absolute relocation target is unsupported".to_owned(),
        )),
        other => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported relocation target {other:?}"
        ))),
    }
}

fn resolve_symbol(
    symbol: object::read::Symbol<'_, '_>,
    section_map: &HashMap<usize, (ImageSection, usize)>,
) -> CodeSlabResult<SectionRef> {
    let section_index = match symbol.section() {
        SymbolSection::Section(index) => index,
        other => {
            return Err(CodeSlabError::UnsupportedRelocation(format!(
                "relocation targets external/undefined symbol {:?} ({other:?})",
                symbol.name().unwrap_or("<unnamed>")
            )));
        }
    };
    let (section, base) = section_map.get(&section_index.0).copied().ok_or_else(|| {
        CodeSlabError::InvalidObject(format!(
            "symbol targets unmapped section {}",
            section_index.0
        ))
    })?;
    let address = usize::try_from(symbol.address())
        .map_err(|_| CodeSlabError::InvalidObject("symbol address overflow".to_owned()))?;
    let offset = base
        .checked_add(address)
        .ok_or_else(|| CodeSlabError::InvalidObject("symbol offset overflow".to_owned()))?;
    Ok(SectionRef { section, offset })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Aarch64PageReloc {
    Page21,
    PageOff12,
}

fn aarch64_page_reloc(reloc: &ParsedReloc) -> Option<Aarch64PageReloc> {
    match reloc.flags {
        RelocationFlags::MachO { r_type, .. } => {
            if r_type == object::macho::ARM64_RELOC_PAGE21 {
                Some(Aarch64PageReloc::Page21)
            } else if r_type == object::macho::ARM64_RELOC_PAGEOFF12 {
                Some(Aarch64PageReloc::PageOff12)
            } else {
                None
            }
        }
        RelocationFlags::Elf { r_type } => {
            if r_type == object::elf::R_AARCH64_ADR_PREL_PG_HI21
                || r_type == object::elf::R_AARCH64_ADR_PREL_PG_HI21_NC
            {
                Some(Aarch64PageReloc::Page21)
            } else if r_type == object::elf::R_AARCH64_ADD_ABS_LO12_NC
                || r_type == object::elf::R_AARCH64_LDST64_ABS_LO12_NC
            {
                Some(Aarch64PageReloc::PageOff12)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn apply_relocation(
    dst: &mut [u8],
    place_off: usize,
    place_addr: usize,
    target_addr: usize,
    reloc: &ParsedReloc,
) -> CodeSlabResult<()> {
    if let Some(page) = aarch64_page_reloc(reloc) {
        return apply_aarch64_page_reloc(dst, place_off, place_addr, target_addr, reloc, page);
    }
    match reloc.kind {
        RelocationKind::None => Ok(()),
        RelocationKind::Absolute => {
            let size = if reloc.size == 0 { 64 } else { reloc.size };
            let implicit = if reloc.implicit_addend {
                read_absolute(dst, place_off, size)? as i128
            } else {
                0
            };
            let value = (target_addr as i128) + (reloc.addend as i128) + implicit;
            write_absolute(dst, place_off, size, value)
        }
        RelocationKind::Relative | RelocationKind::PltRelative => match reloc.encoding {
            RelocationEncoding::AArch64Call => {
                apply_aarch64_call(dst, place_off, place_addr, target_addr, reloc)
            }
            RelocationEncoding::X86Branch
            | RelocationEncoding::X86RipRelative
            | RelocationEncoding::Generic
            | RelocationEncoding::Unknown => {
                let size = if reloc.size == 0 { 32 } else { reloc.size };
                let implicit = if reloc.implicit_addend {
                    read_relative(dst, place_off, size)? as i128
                } else {
                    0
                };
                let value = (target_addr as i128) + (reloc.addend as i128) + implicit
                    - (place_addr as i128);
                write_relative(dst, place_off, size, value)
            }
            other => Err(CodeSlabError::UnsupportedRelocation(format!(
                "unsupported relative encoding {other:?} at {place_off:#x}"
            ))),
        },
        RelocationKind::Got
        | RelocationKind::GotRelative
        | RelocationKind::GotBaseRelative
        | RelocationKind::GotBaseOffset
        | RelocationKind::ImageOffset
        | RelocationKind::SectionOffset
        | RelocationKind::SectionIndex
        | RelocationKind::Unknown => Err(CodeSlabError::UnsupportedRelocation(format!(
            "{:?}/{:?} at {place_off:#x} targeting {target_addr:#x}",
            reloc.kind, reloc.encoding
        ))),
        other => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported relocation kind {other:?} at {place_off:#x}"
        ))),
    }
}

fn apply_aarch64_call(
    dst: &mut [u8],
    place_off: usize,
    place_addr: usize,
    target_addr: usize,
    reloc: &ParsedReloc,
) -> CodeSlabResult<()> {
    let insn = read_u32(dst, place_off)?;
    let implicit = if reloc.implicit_addend {
        sign_extend(u64::from(insn & 0x03ff_ffff), 26) << 2
    } else {
        0
    };
    let delta =
        (target_addr as i128) + (reloc.addend as i128) + (implicit as i128) - (place_addr as i128);
    if delta % 4 != 0 {
        return Err(CodeSlabError::InvalidObject(format!(
            "unaligned AArch64 call relocation delta {delta} at {place_addr:#x}"
        )));
    }
    let pages = delta >> 2;
    if !fits_signed(pages, 26) {
        return Err(CodeSlabError::InvalidObject(format!(
            "AArch64 call relocation out of range: {delta} bytes from {place_addr:#x} to {target_addr:#x}"
        )));
    }
    let imm26 = (pages as u32) & 0x03ff_ffff;
    write_u32(dst, place_off, (insn & !0x03ff_ffff) | imm26)
}

fn apply_aarch64_page_reloc(
    dst: &mut [u8],
    place_off: usize,
    place_addr: usize,
    target_addr: usize,
    reloc: &ParsedReloc,
    page: Aarch64PageReloc,
) -> CodeSlabResult<()> {
    let insn = read_u32(dst, place_off)?;
    let target_with_addend = (target_addr as i128) + (reloc.addend as i128);
    match page {
        Aarch64PageReloc::Page21 => {
            let place_page = (place_addr as i128) & !0xfff;
            let target_page = target_with_addend & !0xfff;
            let pages = (target_page - place_page) >> 12;
            if !fits_signed(pages, 21) {
                return Err(CodeSlabError::InvalidObject(format!(
                    "AArch64 page relocation out of range at {place_addr:#x}"
                )));
            }
            let encoded = (pages as u32) & 0x1f_ffff;
            let immlo = encoded & 0x3;
            let immhi = (encoded >> 2) & 0x7_ffff;
            let cleared = insn & !((0x3 << 29) | (0x7_ffff << 5));
            write_u32(dst, place_off, cleared | (immlo << 29) | (immhi << 5))
        }
        Aarch64PageReloc::PageOff12 => {
            let offset = (target_with_addend & 0xfff) as u32;
            let cleared = insn & !(0xfff << 10);
            write_u32(dst, place_off, cleared | (offset << 10))
        }
    }
}

fn read_absolute(dst: &[u8], offset: usize, bits: u8) -> CodeSlabResult<u64> {
    match bits {
        64 => read_u64(dst, offset),
        32 => read_u32(dst, offset).map(u64::from),
        16 => read_u16(dst, offset).map(u64::from),
        8 => dst.get(offset).copied().map(u64::from).ok_or_else(|| {
            CodeSlabError::InvalidObject("absolute relocation out of bounds".into())
        }),
        _ => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported absolute relocation width {bits}"
        ))),
    }
}

fn write_absolute(dst: &mut [u8], offset: usize, bits: u8, value: i128) -> CodeSlabResult<()> {
    match bits {
        64 => write_u64(
            dst,
            offset,
            u64::try_from(value & 0xffff_ffff_ffff_ffff).unwrap_or(0),
        ),
        32 => {
            if !(-0x8000_0000..=0xffff_ffff).contains(&value) {
                return Err(CodeSlabError::InvalidObject(
                    "32-bit absolute relocation out of range".to_owned(),
                ));
            }
            write_u32(dst, offset, value as u32)
        }
        16 => {
            if !(-0x8000..=0xffff).contains(&value) {
                return Err(CodeSlabError::InvalidObject(
                    "16-bit absolute relocation out of range".to_owned(),
                ));
            }
            write_u16(dst, offset, value as u16)
        }
        8 => {
            if !(-0x80..=0xff).contains(&value) {
                return Err(CodeSlabError::InvalidObject(
                    "8-bit absolute relocation out of range".to_owned(),
                ));
            }
            let slot = dst.get_mut(offset).ok_or_else(|| {
                CodeSlabError::InvalidObject("absolute relocation out of bounds".to_owned())
            })?;
            *slot = value as u8;
            Ok(())
        }
        _ => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported absolute relocation width {bits}"
        ))),
    }
}

fn read_relative(dst: &[u8], offset: usize, bits: u8) -> CodeSlabResult<i64> {
    match bits {
        32 => read_u32(dst, offset).map(|value| i64::from(value as i32)),
        64 => read_u64(dst, offset).map(|value| value as i64),
        16 => read_u16(dst, offset).map(|value| i64::from(value as i16)),
        8 => dst
            .get(offset)
            .copied()
            .map(|value| i64::from(value as i8))
            .ok_or_else(|| {
                CodeSlabError::InvalidObject("relative relocation out of bounds".into())
            }),
        _ => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported relative relocation width {bits}"
        ))),
    }
}

fn write_relative(dst: &mut [u8], offset: usize, bits: u8, value: i128) -> CodeSlabResult<()> {
    match bits {
        32 => {
            if !fits_signed(value, 32) {
                return Err(CodeSlabError::InvalidObject(format!(
                    "32-bit relative relocation out of range: {value}"
                )));
            }
            write_u32(dst, offset, (value as i32) as u32)
        }
        64 => write_u64(dst, offset, value as i64 as u64),
        16 => {
            if !fits_signed(value, 16) {
                return Err(CodeSlabError::InvalidObject(format!(
                    "16-bit relative relocation out of range: {value}"
                )));
            }
            write_u16(dst, offset, (value as i16) as u16)
        }
        8 => {
            if !fits_signed(value, 8) {
                return Err(CodeSlabError::InvalidObject(format!(
                    "8-bit relative relocation out of range: {value}"
                )));
            }
            let slot = dst.get_mut(offset).ok_or_else(|| {
                CodeSlabError::InvalidObject("relative relocation out of bounds".to_owned())
            })?;
            *slot = value as i8 as u8;
            Ok(())
        }
        _ => Err(CodeSlabError::UnsupportedRelocation(format!(
            "unsupported relative relocation width {bits}"
        ))),
    }
}

fn fits_signed(value: i128, bits: u32) -> bool {
    let limit = 1i128 << (bits - 1);
    (-limit..limit).contains(&value)
}

fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

fn read_u16(dst: &[u8], offset: usize) -> CodeSlabResult<u16> {
    let bytes = dst
        .get(offset..offset + 2)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation read out of bounds".to_owned()))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn write_u16(dst: &mut [u8], offset: usize, value: u16) -> CodeSlabResult<()> {
    let slot = dst
        .get_mut(offset..offset + 2)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation write out of bounds".to_owned()))?;
    slot.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn read_u32(dst: &[u8], offset: usize) -> CodeSlabResult<u32> {
    let bytes = dst
        .get(offset..offset + 4)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation read out of bounds".to_owned()))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn write_u32(dst: &mut [u8], offset: usize, value: u32) -> CodeSlabResult<()> {
    let slot = dst
        .get_mut(offset..offset + 4)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation write out of bounds".to_owned()))?;
    slot.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn read_u64(dst: &[u8], offset: usize) -> CodeSlabResult<u64> {
    let bytes = dst
        .get(offset..offset + 8)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation read out of bounds".to_owned()))?;
    Ok(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

fn write_u64(dst: &mut [u8], offset: usize, value: u64) -> CodeSlabResult<()> {
    let slot = dst
        .get_mut(offset..offset + 8)
        .ok_or_else(|| CodeSlabError::InvalidObject("relocation write out of bounds".to_owned()))?;
    slot.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

const fn align_up(value: usize, alignment: usize) -> usize {
    let alignment = if alignment == 0 { 1 } else { alignment };
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + (alignment - remainder)
    }
}

fn align_vec(vec: &mut Vec<u8>, alignment: usize) -> usize {
    let aligned = align_up(vec.len(), alignment);
    if aligned > vec.len() {
        vec.resize(aligned, 0);
    }
    aligned
}
