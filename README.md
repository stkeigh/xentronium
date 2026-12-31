# Xentronium

Xentronium is a unified, zero-dependency, `no_std`-compatible Rust foundation monorepo built with `#![forbid(unsafe_code)]`.

## Workspace Layout

- **Workspace crate naming convention**: Internal and modular workspace crates use the `xtrn-` prefix (e.g., `xtrn-core`).
- **Umbrella crate**: `crates/xentronium` publishes the top-level `xentronium` crate, re-exporting workspace foundations for downstream consumers.

| Crate | Path | Description |
| :--- | :--- | :--- |
| `xtrn-core` | `crates/xtrn-core` | Zero-dependency `no_std` foundation crate. |
| `xentronium` | `crates/xentronium` | Top-level umbrella crate re-exporting Xentronium foundations. |

## Verification

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
