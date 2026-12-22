//! Allocator tuning for the `quorix` binary: purge options at startup and the per-thread collect
//! hook behind [`quorix_common::memory_trim`].
//!
//! mimalloc has no background thread. Freed pages are returned to the OS lazily and only from
//! inside later allocator calls, so after bulk ingest stops nothing would ever purge them, and
//! `mi_collect` only reaches the heap of the calling thread. The binary therefore
//!
//! 1. lowers `purge_delay` at startup ([`configure`]);
//! 2. installs `mi_collect(true)` as the process collector ([`install`]); idle worker threads and
//!    the idle tick call it through [`quorix_common::memory_trim`].
//!
//! The FFI is confined to the `mimalloc_ffi` module below and only exists when mimalloc is the
//! global allocator (same `cfg` as `#[global_allocator]` in `main.rs`). jemalloc builds take their
//! decay settings from the build-time `malloc_conf` in `.cargo/config.toml`, and every other
//! configuration compiles to no-ops.

/// Purge delay applied to the mimalloc arenas, in milliseconds (mimalloc default: 1000).
pub const MIMALLOC_PURGE_DELAY_MS: i64 = 10;

/// Configures the allocator. Call once, before the runtime and any worker pool starts.
pub fn configure() {
    imp::configure();
}

/// Installs the allocator collector used by idle workers. Returns `true` when a collector is
/// active for this build.
pub fn install() -> bool {
    imp::install()
}

/// Name of the active global allocator, for diagnostics.
#[must_use]
pub fn allocator_name() -> &'static str {
    imp::NAME
}

#[cfg(all(
    feature = "allocator-mimalloc",
    not(feature = "allocator-jemalloc"),
    not(all(target_arch = "aarch64", target_env = "musl"))
))]
mod imp {
    pub(super) const NAME: &str = "mimalloc";

    pub(super) fn configure() {
        mimalloc_ffi::configure(super::MIMALLOC_PURGE_DELAY_MS);
    }

    pub(super) fn install() -> bool {
        quorix_common::memory_trim::install_collector(mimalloc_ffi::collect_current_thread)
    }

    // The raw C entry points of the vendored mimalloc (`libmimalloc-sys`, mimalloc v3). The
    // `extended` feature of `libmimalloc-sys` would expose them but needs an extra crate, so they
    // are declared here. They are linked because the `mimalloc` crate is the global allocator.
    #[allow(unsafe_code)]
    pub(super) mod mimalloc_ffi {
        use std::ffi::{c_int, c_long};

        /// `MI_MALLOC_VERSION` of the vendored mimalloc v3 (3.3.2) whose option numbering the
        /// constants below follow. Any other version leaves the options at their defaults.
        const SUPPORTED_MI_VERSION: c_int = 30302;
        /// `mi_option_purge_delay` in the v3 `mi_option_e` enumeration.
        const MI_OPTION_PURGE_DELAY: c_int = 15;
        /// `mi_option_arena_purge_mult` in the v3 `mi_option_e` enumeration.
        const MI_OPTION_ARENA_PURGE_MULT: c_int = 24;

        // SAFETY: these are plain C functions from the statically linked mimalloc. They take and
        // return scalars only, are thread-safe, and have no preconditions on the caller.
        unsafe extern "C" {
            safe fn mi_version() -> c_int;
            safe fn mi_collect(force: bool);
            safe fn mi_option_set(option: c_int, value: c_long);
            #[cfg_attr(not(test), allow(dead_code))]
            safe fn mi_option_get(option: c_int) -> c_long;
        }

        // Keeps the `mimalloc` crate (and with it the native library) linked into every artifact
        // of this crate, including test binaries that do not use it as the global allocator.
        #[allow(dead_code)]
        const _LINK_ANCHOR: usize = std::mem::size_of::<mimalloc::MiMalloc>();

        /// Applies the purge options unless the operator overrides them through the
        /// `MIMALLOC_*` environment variables.
        pub(super) fn configure(purge_delay_ms: i64) {
            if mi_version() != SUPPORTED_MI_VERSION {
                return;
            }
            if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
                mi_option_set(
                    MI_OPTION_PURGE_DELAY,
                    c_long::try_from(purge_delay_ms).unwrap_or(10),
                );
            }
            if std::env::var_os("MIMALLOC_ARENA_PURGE_MULT").is_none() {
                mi_option_set(MI_OPTION_ARENA_PURGE_MULT, 1);
            }
        }

        /// Frees every page of the calling thread's heap that holds no live block and purges the
        /// program-wide arenas. Other threads' heaps are not touched.
        pub(super) fn collect_current_thread() {
            mi_collect(true);
        }

        /// Current `purge_delay`, for tests.
        #[cfg(test)]
        pub(super) fn purge_delay() -> c_long {
            mi_option_get(MI_OPTION_PURGE_DELAY)
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn configure_sets_purge_delay_for_supported_version() {
                if std::env::var_os("MIMALLOC_PURGE_DELAY").is_some() {
                    return;
                }
                assert_eq!(mi_version(), SUPPORTED_MI_VERSION);
                configure(10);
                assert_eq!(purge_delay(), 10);
                assert_eq!(mi_option_get(MI_OPTION_ARENA_PURGE_MULT), 1);
            }

            #[test]
            fn collect_is_callable_and_keeps_allocations_valid() {
                let keep: Vec<Vec<u8>> = (0..64u8).map(|i| vec![i; 4096]).collect();
                let freed: Vec<Vec<u8>> = (0..64).map(|_| vec![0u8; 8192]).collect();
                drop(freed);
                collect_current_thread();
                for (i, v) in keep.iter().enumerate() {
                    assert!(v.iter().all(|b| usize::from(*b) == i));
                }
            }
        }
    }
}

#[cfg(not(all(
    feature = "allocator-mimalloc",
    not(feature = "allocator-jemalloc"),
    not(all(target_arch = "aarch64", target_env = "musl"))
)))]
mod imp {
    #[cfg(all(feature = "allocator-jemalloc", not(target_env = "msvc")))]
    pub(super) const NAME: &str = "jemalloc";
    #[cfg(not(all(feature = "allocator-jemalloc", not(target_env = "msvc"))))]
    pub(super) const NAME: &str = "system";

    pub(super) fn configure() {}

    pub(super) fn install() -> bool {
        false
    }
}
