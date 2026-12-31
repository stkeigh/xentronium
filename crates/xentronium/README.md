# xentronium

Top-level umbrella crate for [Xentronium](https://github.com/stkeigh/xentronium), a unified zero-dependency Rust foundation suite built with `#![forbid(unsafe_code)]`.

Default builds remain strictly `#![no_std]` and re-export `xtrn-core` as `xentronium::core`. Enable opt-in features to pull in Wave 1 crates:

- `crypto` — re-exports `xtrn-crypto` as `xentronium::crypto`
- `syntax` — re-exports `xtrn-syntax` as `xentronium::syntax` (implies `crypto`)
- `cas` — re-exports `xtrn-cas` as `xentronium::cas` (implies `crypto`)
- `graph` — re-exports `xtrn-graph` as `xentronium::graph` (implies `crypto`, `syntax`, `cas`)
- `full` — enables all Wave 1 features

## License

Licensed under either of:

- MIT License (`LICENSE-MIT`)
- Apache License, Version 2.0 (`LICENSE-APACHE`)

at your option.
