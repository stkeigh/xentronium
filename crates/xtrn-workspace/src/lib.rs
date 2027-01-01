// SPDX-License-Identifier: MIT OR Apache-2.0

//! Phase-2 `WorkspaceEnv` global signature freezer, ABI-equivalence class layout planner,
//! and 128-bit BCAST incremental rebuild cutoff solver.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use xtrn_bcast::{hash_fn_alpha_invariant, Bcast128, BcastHasher128};
use xtrn_lexer::{lex_source, SymbolId, SymbolInterner, Token, TokenKind};
use xtrn_syntax_soa::{FlatSyntaxStore, NodeId, NodeKind, SoaParser};

/// Physical register/memory ABI equivalence class enabling generic and newtype code sharing.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub enum AbiEquivClass {
    ZeroSized,
    Scalar8,
    Scalar16,
    Scalar32,
    ScalarWord64,
    Aggregate { size: u32, align: u32 },
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct LayoutSummary {
    pub size: u32,
    pub align: u32,
    pub abi_class: AbiEquivClass,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct FrozenTypeHeader {
    pub name: String,
    pub is_enum: bool,
    pub layout: LayoutSummary,
    pub header_bcast: Bcast128,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct FrozenFnHeader {
    pub name: String,
    pub arity: u8,
    pub return_abi: AbiEquivClass,
    pub sig_bcast: Bcast128,
    pub body_bcast: Option<Bcast128>,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct FrozenCrateSummary {
    pub crate_name: String,
    pub crate_sig_bcast: Bcast128,
    pub types: BTreeMap<String, FrozenTypeHeader>,
    pub functions: BTreeMap<String, FrozenFnHeader>,
}

/// Input compilation unit fed into Phase-2 workspace signature freezing.
#[derive(Copy, Clone, Debug)]
pub struct CrateSourceUnit<'a> {
    pub crate_name: &'a str,
    pub source: &'a str,
    pub dependencies: &'a [&'a str],
}

/// Immutable Phase-2 frozen workspace environment shared across all Phase-3 body workers.
#[derive(Clone, Default, Eq, PartialEq, Debug)]
pub struct WorkspaceEnv {
    pub crates: BTreeMap<String, FrozenCrateSummary>,
    pub reverse_deps: BTreeMap<String, BTreeSet<String>>,
}

/// Incremental work-stealing schedule produced by diffing two `WorkspaceEnv` snapshots.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct RebuildPlan {
    pub recompiled_fns: Vec<(String, String)>,
    pub invalidated_downstream_crates: BTreeSet<String>,
    pub skipped_downstream_crates: BTreeSet<String>,
    pub abi_equiv_clusters: BTreeMap<AbiEquivClass, Vec<(String, String)>>,
}

impl WorkspaceEnv {
    /// Freezes all crate headers, struct/enum ABI layouts, and split signature/body `Bcast128`
    /// hashes across a multi-crate workspace DAG without `.rmeta` disk serialization stalls.
    pub fn freeze_workspace(units: &[CrateSourceUnit<'_>]) -> Result<Self, &'static str> {
        let mut crates = BTreeMap::new();
        let mut reverse_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for unit in units {
            reverse_deps.entry(unit.crate_name.to_owned()).or_default();
            for &dep in unit.dependencies {
                reverse_deps
                    .entry(dep.to_owned())
                    .or_default()
                    .insert(unit.crate_name.to_owned());
            }

            let summary = freeze_single_crate(unit.crate_name, unit.source)?;
            if crates.insert(unit.crate_name.to_owned(), summary).is_some() {
                return Err("Duplicate crate name in workspace freeze");
            }
        }

        Ok(Self {
            crates,
            reverse_deps,
        })
    }

    /// Computes the minimal set of function bodies requiring recompilation and cuts off
    /// downstream dependent crates whenever upstream `crate_sig_bcast` hashes match.
    pub fn compute_rebuild_plan(&self, next: &WorkspaceEnv) -> RebuildPlan {
        let mut sig_changed_crates = BTreeSet::new();
        let mut recompiled_fns_set = BTreeSet::new();

        for (crate_name, next_crate) in &next.crates {
            match self.crates.get(crate_name) {
                None => {
                    sig_changed_crates.insert(crate_name.clone());
                    for fn_name in next_crate.functions.keys() {
                        recompiled_fns_set.insert((crate_name.clone(), fn_name.clone()));
                    }
                }
                Some(prev_crate) => {
                    if prev_crate.crate_sig_bcast != next_crate.crate_sig_bcast {
                        sig_changed_crates.insert(crate_name.clone());
                    }
                    for (fn_name, next_fn) in &next_crate.functions {
                        let needs_rebuild = match prev_crate.functions.get(fn_name) {
                            None => true,
                            Some(prev_fn) => {
                                prev_fn.sig_bcast != next_fn.sig_bcast
                                    || prev_fn.body_bcast != next_fn.body_bcast
                            }
                        };
                        if needs_rebuild {
                            recompiled_fns_set.insert((crate_name.clone(), fn_name.clone()));
                        }
                    }
                }
            }
        }

        // Propagate transitive downstream invalidations ONLY for crates whose public signature
        // hash (`crate_sig_bcast`) actually changed.
        let mut invalidated_downstream_crates = BTreeSet::new();
        let mut worklist: Vec<String> = sig_changed_crates.iter().cloned().collect();
        while let Some(changed) = worklist.pop() {
            if let Some(dependents) = next.reverse_deps.get(&changed) {
                for dep in dependents {
                    if invalidated_downstream_crates.insert(dep.clone()) {
                        worklist.push(dep.clone());
                        if let Some(dep_crate) = next.crates.get(dep) {
                            for fn_name in dep_crate.functions.keys() {
                                recompiled_fns_set.insert((dep.clone(), fn_name.clone()));
                            }
                        }
                    }
                }
            }
        }

        // Record downstream dependents that were spared rebuilds because body-only edits left
        // upstream `crate_sig_bcast` intact.
        let mut skipped_downstream_crates = BTreeSet::new();
        for (crate_name, _) in &recompiled_fns_set {
            if !sig_changed_crates.contains(crate_name)
                && let Some(dependents) = next.reverse_deps.get(crate_name) {
                    for dep in dependents {
                        if !invalidated_downstream_crates.contains(dep) {
                            skipped_downstream_crates.insert(dep.clone());
                        }
                    }
                }
        }

        let mut abi_equiv_clusters: BTreeMap<AbiEquivClass, Vec<(String, String)>> = BTreeMap::new();
        for (crate_name, c_sum) in &next.crates {
            for (ty_name, ty_hdr) in &c_sum.types {
                abi_equiv_clusters
                    .entry(ty_hdr.layout.abi_class)
                    .or_default()
                    .push((crate_name.clone(), ty_name.clone()));
            }
        }

        RebuildPlan {
            recompiled_fns: recompiled_fns_set.into_iter().collect(),
            invalidated_downstream_crates,
            skipped_downstream_crates,
            abi_equiv_clusters,
        }
    }
}

fn freeze_single_crate(crate_name: &str, src: &str) -> Result<FrozenCrateSummary, &'static str> {
    let mut syms = SymbolInterner::new();
    let tokens = lex_source(src, &mut syms);
    let mut parser = SoaParser::new(&tokens);
    let root = parser
        .parse_module_items()
        .map_err(|_| "Syntax error freezing crate headers")?;

    let mut types = BTreeMap::new();
    let mut functions = BTreeMap::new();
    collect_module_headers(
        &parser.store,
        &syms,
        &tokens,
        root,
        "",
        &mut types,
        &mut functions,
    )?;

    let mut crate_hasher = BcastHasher128::new();
    crate_hasher.write_u8(0xC0);
    crate_hasher.write_bytes(crate_name.as_bytes());
    crate_hasher.write_u32(types.len() as u32);
    for ty in types.values() {
        crate_hasher.write_u64(ty.header_bcast.hi);
        crate_hasher.write_u64(ty.header_bcast.lo);
    }
    crate_hasher.write_u32(functions.len() as u32);
    for func in functions.values() {
        crate_hasher.write_u64(func.sig_bcast.hi);
        crate_hasher.write_u64(func.sig_bcast.lo);
    }

    Ok(FrozenCrateSummary {
        crate_name: crate_name.to_owned(),
        crate_sig_bcast: crate_hasher.finish(),
        types,
        functions,
    })
}

fn collect_module_headers(
    store: &FlatSyntaxStore,
    syms: &SymbolInterner,
    tokens: &[Token],
    mod_root: NodeId,
    prefix: &str,
    types: &mut BTreeMap<String, FrozenTypeHeader>,
    functions: &mut BTreeMap<String, FrozenFnHeader>,
) -> Result<(), &'static str> {
    let r_idx = mod_root.0 as usize;
    let list_start = store.lhs[r_idx] as usize;
    let list_len = store.rhs[r_idx] as usize;
    let items: Vec<NodeId> = store.node_lists[list_start..list_start + list_len].to_vec();

    for item_id in items {
        let idx = item_id.0 as usize;
        match store.kinds[idx] {
            NodeKind::StructDef => {
                let raw_name = syms
                    .resolve(SymbolId(store.lhs[idx]))
                    .ok_or("Missing struct symbol")?;
                let qualified = qualify_name(prefix, raw_name);
                let f_start = store.rhs[idx] as usize;
                let f_len = store.extra[idx] as usize;

                let mut h = BcastHasher128::new();
                h.write_u8(0xA1);
                h.write_u8(store.flags[idx]);
                h.write_bytes(qualified.as_bytes());
                h.write_u32(f_len as u32);

                let mut offset = 0u32;
                let mut max_align = 1u32;
                for i in 0..f_len {
                    let fid = store.node_lists[f_start + i].0 as usize;
                    h.write_u8(store.flags[fid]);
                    let fname = syms
                        .resolve(SymbolId(store.lhs[fid]))
                        .ok_or("Missing field name")?;
                    let fty = syms
                        .resolve(SymbolId(store.rhs[fid]))
                        .ok_or("Missing field type")?;
                    h.write_bytes(fname.as_bytes());
                    h.write_bytes(fty.as_bytes());

                    let f_layout = classify_type_name_layout(fty, types);
                    max_align = max_align.max(f_layout.align);
                    offset = align_up(offset, f_layout.align) + f_layout.size;
                }
                let total_size = align_up(offset, max_align);
                let abi_class = classify_abi(total_size, max_align, f_len == 1);
                let layout = LayoutSummary {
                    size: total_size,
                    align: max_align,
                    abi_class,
                };
                h.write_u32(layout.size);
                h.write_u32(layout.align);

                types.insert(
                    qualified.clone(),
                    FrozenTypeHeader {
                        name: qualified,
                        is_enum: false,
                        layout,
                        header_bcast: h.finish(),
                    },
                );
            }
            NodeKind::EnumDef => {
                let raw_name = syms
                    .resolve(SymbolId(store.lhs[idx]))
                    .ok_or("Missing enum symbol")?;
                let qualified = qualify_name(prefix, raw_name);
                let v_start = store.rhs[idx] as usize;
                let v_len = store.extra[idx] as usize;

                let mut h = BcastHasher128::new();
                h.write_u8(0xA2);
                h.write_u8(store.flags[idx]);
                h.write_bytes(qualified.as_bytes());
                h.write_u32(v_len as u32);

                let mut max_payload_size = 0u32;
                let mut max_align = 1u32;
                for i in 0..v_len {
                    let vid = store.node_lists[v_start + i].0 as usize;
                    let vname = syms
                        .resolve(SymbolId(store.lhs[vid]))
                        .ok_or("Missing variant name")?;
                    h.write_bytes(vname.as_bytes());
                    let payload_raw = store.rhs[vid];
                    if payload_raw == u32::MAX {
                        h.write_u8(0);
                    } else {
                        h.write_u8(1);
                        let pty = syms
                            .resolve(SymbolId(payload_raw))
                            .ok_or("Missing variant payload type")?;
                        h.write_bytes(pty.as_bytes());
                        let p_layout = classify_type_name_layout(pty, types);
                        max_payload_size = max_payload_size.max(p_layout.size);
                        max_align = max_align.max(p_layout.align);
                    }
                }
                let tag_bytes = if v_len <= 1 { 0 } else { 1 };
                let raw_size = align_up(tag_bytes, max_align) + max_payload_size;
                let total_size = align_up(raw_size, max_align);
                let abi_class = classify_abi(total_size, max_align, false);
                let layout = LayoutSummary {
                    size: total_size,
                    align: max_align,
                    abi_class,
                };

                types.insert(
                    qualified.clone(),
                    FrozenTypeHeader {
                        name: qualified,
                        is_enum: true,
                        layout,
                        header_bcast: h.finish(),
                    },
                );
            }
            NodeKind::FnDef => {
                let hdr = freeze_fn_node(store, syms, tokens, item_id, prefix, types)?;
                functions.insert(hdr.name.clone(), hdr);
            }
            NodeKind::ImplBlock => {
                let self_name = syms
                    .resolve(SymbolId(store.rhs[idx]))
                    .ok_or("Missing impl target symbol")?;
                let impl_prefix = qualify_name(prefix, self_name);
                let m_len = usize::from(store.flags[idx]);
                let m_start = store.extra[idx] as usize;
                for i in 0..m_len {
                    let mid = store.node_lists[m_start + i];
                    let hdr = freeze_fn_node(store, syms, tokens, mid, &impl_prefix, types)?;
                    functions.insert(hdr.name.clone(), hdr);
                }
            }
            NodeKind::ModDef => {
                let mod_name = syms
                    .resolve(SymbolId(store.lhs[idx]))
                    .ok_or("Missing mod name")?;
                let inner_raw = store.rhs[idx];
                if inner_raw != u32::MAX {
                    let next_prefix = qualify_name(prefix, mod_name);
                    collect_module_headers(
                        store,
                        syms,
                        tokens,
                        NodeId(inner_raw),
                        &next_prefix,
                        types,
                        functions,
                    )?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn freeze_fn_node(
    store: &FlatSyntaxStore,
    syms: &SymbolInterner,
    tokens: &[Token],
    fn_id: NodeId,
    prefix: &str,
    known_types: &BTreeMap<String, FrozenTypeHeader>,
) -> Result<FrozenFnHeader, &'static str> {
    let idx = fn_id.0 as usize;
    let raw_name = syms
        .resolve(SymbolId(store.lhs[idx]))
        .ok_or("Missing function name")?;
    let qualified = qualify_name(prefix, raw_name);
    let arity = store.flags[idx];
    let p_start = store.rhs[idx] as usize;
    let p_len = usize::from(arity);
    let param_syms = &store.params_pool[p_start..p_start + p_len];

    let fn_span = store.spans[idx];
    let body_raw = store.extra[idx];
    let sig_end = if body_raw == u32::MAX {
        fn_span.end
    } else {
        store.spans[body_raw as usize].start
    };

    let mut sig_hasher = BcastHasher128::new();
    sig_hasher.write_u8(0xF8);
    sig_hasher.write_bytes(qualified.as_bytes());
    sig_hasher.write_u8(arity);

    let mut return_abi = AbiEquivClass::ZeroSized;
    let mut saw_arrow = false;

    for tok in tokens {
        if tok.span.start < fn_span.start {
            continue;
        }
        if tok.span.end > sig_end || tok.kind == TokenKind::Eof {
            break;
        }
        match tok.kind {
            TokenKind::Ident(sym) => {
                if let Some(pos) = param_syms.iter().position(|&p| p == sym) {
                    // Canonicalize parameter binder names so renaming `x: u64` -> `y: u64`
                    // preserves `sig_bcast` without false downstream invalidations.
                    sig_hasher.write_u8(0xB0);
                    sig_hasher.write_u32(pos as u32);
                } else {
                    let text = syms.resolve(sym).ok_or("Missing signature identifier")?;
                    sig_hasher.write_u8(0xB1);
                    sig_hasher.write_bytes(text.as_bytes());
                    if saw_arrow {
                        return_abi = classify_type_name_layout(text, known_types).abi_class;
                        saw_arrow = false;
                    }
                }
            }
            TokenKind::Lifetime(_) => {
                sig_hasher.write_u8(0xB2);
            }
            TokenKind::Arrow => {
                saw_arrow = true;
                sig_hasher.write_u8(0xB3);
            }
            other => {
                sig_hasher.write_u8(token_discriminant(other));
            }
        }
    }

    let body_bcast = if body_raw == u32::MAX {
        None
    } else {
        Some(hash_fn_alpha_invariant(store, syms, fn_id)?)
    };

    Ok(FrozenFnHeader {
        name: qualified,
        arity,
        return_abi,
        sig_bcast: sig_hasher.finish(),
        body_bcast,
    })
}

fn qualify_name(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}::{name}")
    }
}

fn align_up(offset: u32, align: u32) -> u32 {
    let mask = align - 1;
    (offset + mask) & !mask
}

fn classify_abi(size: u32, align: u32, single_field: bool) -> AbiEquivClass {
    match (size, align, single_field) {
        (0, _, _) => AbiEquivClass::ZeroSized,
        (1, 1, true) => AbiEquivClass::Scalar8,
        (2, 2, true) => AbiEquivClass::Scalar16,
        (4, 4, true) => AbiEquivClass::Scalar32,
        (8, 8, true) => AbiEquivClass::ScalarWord64,
        _ => AbiEquivClass::Aggregate { size, align },
    }
}

fn classify_type_name_layout(
    ty_name: &str,
    known: &BTreeMap<String, FrozenTypeHeader>,
) -> LayoutSummary {
    if let Some(existing) = known.get(ty_name) {
        return existing.layout;
    }
    let (size, align) = match ty_name {
        "bool" | "u8" | "i8" => (1, 1),
        "u16" | "i16" => (2, 2),
        "u32" | "i32" | "f32" | "char" => (4, 4),
        _ => (8, 8),
    };
    LayoutSummary {
        size,
        align,
        abi_class: classify_abi(size, align, true),
    }
}

fn token_discriminant(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::KwPub => 1,
        TokenKind::KwFn => 2,
        TokenKind::KwMut => 3,
        TokenKind::LParen => 4,
        TokenKind::RParen => 5,
        TokenKind::LAngle => 6,
        TokenKind::RAngle => 7,
        TokenKind::Colon => 8,
        TokenKind::Comma => 9,
        TokenKind::Amp => 10,
        TokenKind::Star => 11,
        TokenKind::Plus => 12,
        _ => 99,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_edit_recompiles_only_modified_fn_and_skips_downstream_crates() {
        let math_v1 = r#"
            pub struct Millis { pub raw: u64 }
            pub struct UserId { pub id: u64 }
            pub fn scale_time(dt: u64, factor: u64) -> u64 {
                let b = Box(dt + factor);
                return *b + 1;
            }
        "#;
        let engine_src = r#"
            pub fn tick_frame(now: u64) -> u64 {
                return now + 16;
            }
        "#;
        let app_src = r#"
            pub fn run_app(seed: u64) -> u64 {
                return seed + 1;
            }
        "#;

        let env_v1 = WorkspaceEnv::freeze_workspace(&[
            CrateSourceUnit {
                crate_name: "core_math",
                source: math_v1,
                dependencies: &[],
            },
            CrateSourceUnit {
                crate_name: "sim_engine",
                source: engine_src,
                dependencies: &["core_math"],
            },
            CrateSourceUnit {
                crate_name: "game_app",
                source: app_src,
                dependencies: &["sim_engine"],
            },
        ])
        .expect("v1 freezes");

        // 1. Comment + parameter rename + local variable rename -> ZERO functions recompiled!
        let math_v1_renamed = r#"
            /* Updated doc comment without semantic change */
            pub struct Millis { pub raw: u64 }
            pub struct UserId { pub id: u64 }
            pub fn scale_time(delta_t: u64, mult: u64) -> u64 {
                let slot = Box(delta_t + mult);
                return *slot + 1;
            }
        "#;
        let env_renamed = WorkspaceEnv::freeze_workspace(&[
            CrateSourceUnit {
                crate_name: "core_math",
                source: math_v1_renamed,
                dependencies: &[],
            },
            CrateSourceUnit {
                crate_name: "sim_engine",
                source: engine_src,
                dependencies: &["core_math"],
            },
            CrateSourceUnit {
                crate_name: "game_app",
                source: app_src,
                dependencies: &["sim_engine"],
            },
        ])
        .expect("renamed freezes");

        let noop_plan = env_v1.compute_rebuild_plan(&env_renamed);
        assert!(noop_plan.recompiled_fns.is_empty());
        assert!(noop_plan.invalidated_downstream_crates.is_empty());

        // Verify ABI-equivalence clustering groups `Millis` and `UserId` into `ScalarWord64`
        let word64_cluster = &noop_plan.abi_equiv_clusters[&AbiEquivClass::ScalarWord64];
        assert!(word64_cluster.contains(&("core_math".to_owned(), "Millis".to_owned())));
        assert!(word64_cluster.contains(&("core_math".to_owned(), "UserId".to_owned())));

        // 2. Body-only change (`+ 1` -> `+ 99`) -> ONLY `core_math::scale_time` recompiles;
        // downstream `sim_engine` and `game_app` are completely skipped!
        let math_v2_body_only = r#"
            pub struct Millis { pub raw: u64 }
            pub struct UserId { pub id: u64 }
            pub fn scale_time(dt: u64, factor: u64) -> u64 {
                let b = Box(dt + factor);
                return *b + 99;
            }
        "#;
        let env_v2 = WorkspaceEnv::freeze_workspace(&[
            CrateSourceUnit {
                crate_name: "core_math",
                source: math_v2_body_only,
                dependencies: &[],
            },
            CrateSourceUnit {
                crate_name: "sim_engine",
                source: engine_src,
                dependencies: &["core_math"],
            },
            CrateSourceUnit {
                crate_name: "game_app",
                source: app_src,
                dependencies: &["sim_engine"],
            },
        ])
        .expect("v2 freezes");

        let body_plan = env_v1.compute_rebuild_plan(&env_v2);
        assert_eq!(
            body_plan.recompiled_fns,
            vec![("core_math".to_owned(), "scale_time".to_owned())]
        );
        assert!(body_plan.invalidated_downstream_crates.is_empty());
        assert!(body_plan.skipped_downstream_crates.contains("sim_engine"));

        // 3. Public signature change (`u64` -> `u32`) -> invalidates transitive dependents!
        let math_v3_sig_change = r#"
            pub struct Millis { pub raw: u32 }
            pub struct UserId { pub id: u64 }
            pub fn scale_time(dt: u32, factor: u64) -> u64 {
                let b = Box(dt + factor);
                return *b + 99;
            }
        "#;
        let env_v3 = WorkspaceEnv::freeze_workspace(&[
            CrateSourceUnit {
                crate_name: "core_math",
                source: math_v3_sig_change,
                dependencies: &[],
            },
            CrateSourceUnit {
                crate_name: "sim_engine",
                source: engine_src,
                dependencies: &["core_math"],
            },
            CrateSourceUnit {
                crate_name: "game_app",
                source: app_src,
                dependencies: &["sim_engine"],
            },
        ])
        .expect("v3 freezes");

        let sig_plan = env_v2.compute_rebuild_plan(&env_v3);
        assert!(sig_plan
            .invalidated_downstream_crates
            .contains("sim_engine"));
        assert!(sig_plan.invalidated_downstream_crates.contains("game_app"));
    }
}
