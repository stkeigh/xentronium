#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

//! Top-level umbrella crate for Xentronium.

pub use xtrn_core as core;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reexports_core_version() {
        assert_eq!(core::version(), env!("CARGO_PKG_VERSION"));
    }
}
