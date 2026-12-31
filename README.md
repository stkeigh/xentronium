# Xentronium

Xentronium is a unified, zero-dependency, `no_std`-first Rust foundation monorepo built with `#![forbid(unsafe_code)]`.

## Workspace Layout

- **Workspace crate naming convention**: Internal and modular workspace crates use the `xtrn-` prefix.
- **Umbrella crate**: `crates/xentronium` publishes the top-level `xentronium` crate, keeping default builds strictly `#![no_std]` with opt-in features (`crypto`, `syntax`, `cas`, `graph`, `full`).

| Crate | Path | Provenance | Description |
| :--- | :--- | :--- | :--- |
| `xtrn-core` | `crates/xtrn-core` | native | Zero-dependency `#![no_std]` foundation crate. |
| `xtrn-crypto` | `crates/xtrn-crypto` | `stkeigh/interlinked@713852a4` | Safe Rust crypto (SHA, BLAKE3, KDF, AEAD, Ed25519, Shamir, PQ hybrid). |
| `xtrn-syntax` | `crates/xtrn-syntax` | `stkeigh/interlinked@713852a4` | Lossless green CST, lexer, parser, analyzer, and reconciler. |
| `xtrn-cas` | `crates/xtrn-cas` | `stkeigh/interlinked@713852a4` | Dual-keyed CAS, FastCDC, LZ77, RIBLT, LSM store, and RAID-6 WAL. |
| `xtrn-graph` | `crates/xtrn-graph` | `stkeigh/interlinked@713852a4` | SoA CSR topology, lane checkpoints, layers, oplog, and SCC unbraid. |
| `xentronium` | `crates/xentronium` | native | Top-level umbrella crate re-exporting Xentronium foundations. |

## Verification

```sh
cargo test --workspace
cargo test -p xentronium --all-features
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p xentronium --all-targets --all-features -- -D warnings
```

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
