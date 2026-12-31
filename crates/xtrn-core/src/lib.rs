#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

//! Core zero-dependency `no_std` foundation for Xentronium.

/// Returns the version of the `xtrn-core` crate.
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert!(!version().is_empty());
        assert_eq!(version(), "0.1.0");
    }
}
