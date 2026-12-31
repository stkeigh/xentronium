#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

//! Top-level umbrella crate for Xentronium.
//!
//! Default builds remain strictly `#![no_std]` and re-export only `xtrn-core`.
//! Opt-in features (`crypto`, `syntax`, `cas`, `graph`, or `full`) re-export
//! the lifted Wave 1 crates.

pub use xtrn_core as core;

#[cfg(feature = "crypto")]
pub use xtrn_crypto as crypto;

#[cfg(feature = "syntax")]
pub use xtrn_syntax as syntax;

#[cfg(feature = "cas")]
pub use xtrn_cas as cas;

#[cfg(feature = "graph")]
pub use xtrn_graph as graph;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reexports_core_version() {
        assert_eq!(core::version(), env!("CARGO_PKG_VERSION"));
    }
}
