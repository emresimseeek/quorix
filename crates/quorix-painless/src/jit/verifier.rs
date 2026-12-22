//! Static zero-trap verification for Tier-1 Cranelift IR.
//!
//! Every instruction in every block is inspected. The pass rejects all
//! Cranelift trap opcodes (`trap`, `trapz`, `trapnz`, `debugtrap`), trapping
//! integer division/remainder and float-to-int conversions, overflow traps,
//! and any instruction carrying an explicit trap code.

#![deny(unsafe_code)]

use cranelift_codegen::ir::{Function, Opcode};

/// A single zero-trap violation discovered in a Cranelift function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroTrapViolation {
    /// Name of the offending block (debug formatting).
    pub block: String,
    /// Instruction opcode name.
    pub opcode: String,
    /// Human-readable reason.
    pub reason: String,
}

impl std::fmt::Display for ZeroTrapViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "zero-trap violation in block {}: {} ({})",
            self.block, self.opcode, self.reason
        )
    }
}

/// Returns `true` when `opcode` is a forbidden trap-capable opcode.
fn is_forbidden_opcode(opcode: Opcode) -> &'static str {
    match opcode {
        Opcode::Trap => "explicit trap instruction",
        Opcode::Trapz => "conditional trapz instruction",
        Opcode::Trapnz => "conditional trapnz instruction",
        Opcode::Debugtrap => "debug trap instruction",
        Opcode::Udiv => "trapping unsigned division",
        Opcode::Sdiv => "trapping signed division",
        Opcode::Urem => "trapping unsigned remainder",
        Opcode::Srem => "trapping signed remainder",
        Opcode::FcvtToUint => "trapping float-to-unsigned conversion",
        Opcode::FcvtToSint => "trapping float-to-signed conversion",
        Opcode::UaddOverflowTrap => "trapping checked addition",
        _ => "",
    }
}

/// Verifies that `func` contains zero hardware trap instructions or
/// trap-capable arithmetic opcodes.
pub fn verify_zero_traps(func: &Function) -> Result<(), ZeroTrapViolation> {
    for block in func.layout.blocks() {
        let block_name = format!("{block:?}");
        for inst in func.layout.block_insts(block) {
            let data = &func.dfg.insts[inst];
            let opcode = data.opcode();
            let forbidden = is_forbidden_opcode(opcode);
            if !forbidden.is_empty() {
                return Err(ZeroTrapViolation {
                    block: block_name,
                    opcode: format!("{opcode:?}"),
                    reason: forbidden.to_owned(),
                });
            }
            if data.trap_code().is_some() {
                return Err(ZeroTrapViolation {
                    block: block_name,
                    opcode: format!("{opcode:?}"),
                    reason: "instruction carries a trap code".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Verifies every function in a slice and returns all violations found.
pub fn verify_zero_traps_all(
    functions: &[(String, Function)],
) -> Result<(), Vec<(String, ZeroTrapViolation)>> {
    let mut violations = Vec::new();
    for (name, func) in functions {
        if let Err(violation) = verify_zero_traps(func) {
            violations.push((name.clone(), violation));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}
