// SPDX-License-Identifier: MIT OR Apache-2.0

//! ULSC-compatible 128-bit alpha-invariant BCAST semantic hasher and `.rsk` (Rust Surface Skin)
//! binary capsule interchange bridge between `rust-werx` and Dekker.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use xtrn_lexer::{lex_source, SymbolId, SymbolInterner};
use xtrn_rvsdg::{ArithOp, LaminarStratum, PlacementRvsdgStore, RegionId, RvsdgNode, ValId};
use xtrn_syntax_soa::{FlatSyntaxStore, NodeId, NodeKind, SoaParser};

/// 128-bit canonical BCAST semantic digest invariant to comments, whitespace, and local renames.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct Bcast128 {
    pub hi: u64,
    pub lo: u64,
}

/// Deterministic two-lane 128-bit sponge mixer with domain-separated avalanche finalization.
#[derive(Clone, Debug)]
pub struct BcastHasher128 {
    s0: u64,
    s1: u64,
    count: u64,
}

impl Default for BcastHasher128 {
    fn default() -> Self {
        Self::new()
    }
}

impl BcastHasher128 {
    pub fn new() -> Self {
        Self {
            s0: 0x554C_5343_4243_4153, // "ULSCBCAS"
            s1: 0x5253_4B5F_5630_3031, // "RSK_V001"
            count: 0,
        }
    }

    #[inline]
    fn mix_word(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn write_u8(&mut self, tag: u8) {
        self.write_u64(u64::from(tag) | 0x0100_0000_0000_0000);
    }

    pub fn write_u32(&mut self, val: u32) {
        self.write_u64(u64::from(val) | 0x0400_0000_0000_0000);
    }

    pub fn write_u64(&mut self, val: u64) {
        self.count = self.count.wrapping_add(1);
        let m = Self::mix_word(val ^ self.count.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        self.s0 = Self::mix_word(self.s0 ^ m);
        self.s1 = Self::mix_word(self.s1.rotate_left(23).wrapping_add(m ^ self.s0));
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[i..i + 8]);
            self.write_u64(u64::from_le_bytes(buf));
            i += 8;
        }
        if i < bytes.len() {
            let mut tail = [0u8; 8];
            tail[..bytes.len() - i].copy_from_slice(&bytes[i..]);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    pub fn finish(&self) -> Bcast128 {
        let hi = Self::mix_word(self.s0 ^ self.count);
        let lo = Self::mix_word(self.s1 ^ hi.rotate_left(17));
        Bcast128 { hi, lo }
    }
}

/// Computes an alpha-invariant 128-bit BCAST digest over a parsed Rust function in `FlatSyntaxStore`.
///
/// Function parameters and local `let` bindings are canonicalized to lexical de Bruijn indices so
/// renaming local variables, reformatting whitespace, or editing comments leaves the 128-bit hash
/// unchanged, while any semantic edit avalanches across both lanes.
pub fn hash_fn_alpha_invariant(
    store: &FlatSyntaxStore,
    syms: &SymbolInterner,
    fn_node: NodeId,
) -> Result<Bcast128, &'static str> {
    let f_idx = fn_node.0 as usize;
    if store.kinds.get(f_idx) != Some(&NodeKind::FnDef) {
        return Err("Expected NodeKind::FnDef for BCAST function hashing");
    }

    let mut hasher = BcastHasher128::new();
    hasher.write_u8(0xF0); // FnDef domain tag

    let fn_sym = SymbolId(store.lhs[f_idx]);
    let fn_name = syms.resolve(fn_sym).ok_or("Missing function symbol")?;
    hasher.write_bytes(fn_name.as_bytes());

    let params_len = usize::from(store.flags[f_idx]);
    let params_start = store.rhs[f_idx] as usize;
    hasher.write_u32(params_len as u32);

    let mut scopes: Vec<BTreeMap<SymbolId, u32>> = vec![BTreeMap::new()];
    let mut next_binder: u32 = 0;
    for i in 0..params_len {
        let p_sym = store.params_pool[params_start + i];
        scopes[0].insert(p_sym, next_binder);
        next_binder += 1;
    }

    let body_raw = store.extra[f_idx];
    if body_raw == u32::MAX {
        hasher.write_u8(0x00); // Signature-only trait method
    } else {
        hasher.write_u8(0x01);
        hash_syntax_subtree(
            store,
            syms,
            NodeId(body_raw),
            &mut scopes,
            &mut next_binder,
            &mut hasher,
        )?;
    }

    Ok(hasher.finish())
}

fn hash_syntax_subtree(
    store: &FlatSyntaxStore,
    syms: &SymbolInterner,
    nid: NodeId,
    scopes: &mut Vec<BTreeMap<SymbolId, u32>>,
    next_binder: &mut u32,
    hasher: &mut BcastHasher128,
) -> Result<(), &'static str> {
    let idx = nid.0 as usize;
    let kind = *store.kinds.get(idx).ok_or("NodeId out of bounds")?;
    hasher.write_u8(kind as u8);

    match kind {
        NodeKind::IntLit => {
            let val = store.int_pool[store.lhs[idx] as usize];
            hasher.write_u64(val);
        }
        NodeKind::VarRef => {
            let sym = SymbolId(store.lhs[idx]);
            if let Some(canonical_slot) = scopes.iter().rev().find_map(|s| s.get(&sym).copied()) {
                hasher.write_u8(0xB1); // Bound local variable (de Bruijn slot)
                hasher.write_u32(canonical_slot);
            } else {
                hasher.write_u8(0xF1); // Free / external symbol reference
                let text = syms.resolve(sym).ok_or("Unresolved free symbol")?;
                hasher.write_bytes(text.as_bytes());
            }
        }
        NodeKind::Deref | NodeKind::BoxAlloc | NodeKind::ReturnStmt => {
            hash_syntax_subtree(
                store,
                syms,
                NodeId(store.lhs[idx]),
                scopes,
                next_binder,
                hasher,
            )?;
        }
        NodeKind::Add | NodeKind::Sub | NodeKind::EqEq => {
            hash_syntax_subtree(
                store,
                syms,
                NodeId(store.lhs[idx]),
                scopes,
                next_binder,
                hasher,
            )?;
            hash_syntax_subtree(
                store,
                syms,
                NodeId(store.rhs[idx]),
                scopes,
                next_binder,
                hasher,
            )?;
        }
        NodeKind::LetStmt => {
            hasher.write_u8(store.flags[idx]); // mutability bit is semantically significant
            let init = NodeId(store.rhs[idx]);
            hash_syntax_subtree(store, syms, init, scopes, next_binder, hasher)?;
            let sym = SymbolId(store.lhs[idx]);
            let slot = *next_binder;
            *next_binder += 1;
            if let Some(top) = scopes.last_mut() {
                top.insert(sym, slot);
            }
            hasher.write_u32(slot);
        }
        NodeKind::IfExpr => {
            hash_syntax_subtree(
                store,
                syms,
                NodeId(store.lhs[idx]),
                scopes,
                next_binder,
                hasher,
            )?;
            hash_syntax_subtree(
                store,
                syms,
                NodeId(store.rhs[idx]),
                scopes,
                next_binder,
                hasher,
            )?;
            let else_raw = store.extra[idx];
            if else_raw == u32::MAX {
                hasher.write_u8(0);
            } else {
                hasher.write_u8(1);
                hash_syntax_subtree(
                    store,
                    syms,
                    NodeId(else_raw),
                    scopes,
                    next_binder,
                    hasher,
                )?;
            }
        }
        NodeKind::Block => {
            scopes.push(BTreeMap::new());
            let start = store.lhs[idx] as usize;
            let len = store.rhs[idx] as usize;
            hasher.write_u32(len as u32);
            for i in 0..len {
                let child = store.node_lists[start + i];
                hash_syntax_subtree(store, syms, child, scopes, next_binder, hasher)?;
            }
            scopes.pop();
        }
        _ => return Err("Unsupported item node inside function body BCAST hash"),
    }
    Ok(())
}

/// Computes an arena-offset-invariant 128-bit BCAST digest over a Placement-RVSDG region.
pub fn hash_rvsdg_region(
    rvsdg: &PlacementRvsdgStore,
    reg_id: RegionId,
) -> Result<Bcast128, &'static str> {
    let mut hasher = BcastHasher128::new();
    hash_rvsdg_region_into(rvsdg, reg_id, &mut hasher)?;
    Ok(hasher.finish())
}

fn hash_rvsdg_region_into(
    rvsdg: &PlacementRvsdgStore,
    reg_id: RegionId,
    hasher: &mut BcastHasher128,
) -> Result<(), &'static str> {
    let reg = rvsdg
        .regions
        .get(reg_id.0 as usize)
        .ok_or("Invalid RegionId")?;
    let base = reg.nodes_start;
    let rel = |v: ValId| -> u32 { v.0.wrapping_sub(base) };

    hasher.write_u8(0xD0);
    hasher.write_u32(reg.nodes_len);
    let start = reg.nodes_start as usize;
    let nodes = rvsdg
        .nodes
        .get(start..start + reg.nodes_len as usize)
        .ok_or("RVSDG nodes slice OOB")?;

    for &node in nodes {
        match node {
            RvsdgNode::RegionArg {
                index,
                is_mem_token,
            } => {
                hasher.write_u8(1);
                hasher.write_u32(u32::from(index));
                hasher.write_u8(u8::from(is_mem_token));
            }
            RvsdgNode::ConstU64(c) => {
                hasher.write_u8(2);
                hasher.write_u64(c);
            }
            RvsdgNode::DemotedSlotAddr {
                frame_base,
                byte_offset,
                stratum,
            } => {
                hasher.write_u8(3);
                hasher.write_u32(rel(frame_base));
                hasher.write_u32(byte_offset);
                hasher.write_u8(stratum_tag(stratum));
            }
            RvsdgNode::SlotProject {
                base_slot,
                byte_offset,
            } => {
                hasher.write_u8(4);
                hasher.write_u32(rel(base_slot));
                hasher.write_u32(byte_offset);
            }
            RvsdgNode::Binary { op, lhs, rhs } => {
                hasher.write_u8(5);
                hasher.write_u8(arith_tag(op));
                hasher.write_u32(rel(lhs));
                hasher.write_u32(rel(rhs));
            }
            RvsdgNode::SlotReadU64 { slot, mem_in } => {
                hasher.write_u8(6);
                hasher.write_u32(rel(slot));
                hasher.write_u32(rel(mem_in));
            }
            RvsdgNode::SlotWriteU64 { slot, val, mem_in } => {
                hasher.write_u8(7);
                hasher.write_u32(rel(slot));
                hasher.write_u32(rel(val));
                hasher.write_u32(rel(mem_in));
            }
            RvsdgNode::Gamma {
                cond,
                inputs_start,
                inputs_len,
                then_region,
                else_region,
                output_idx,
                is_mem_token,
            } => {
                hasher.write_u8(8);
                hasher.write_u32(rel(cond));
                hasher.write_u32(u32::from(inputs_len));
                let e_start = inputs_start as usize;
                for &inp in &rvsdg.edge_pool[e_start..e_start + inputs_len as usize] {
                    hasher.write_u32(rel(inp));
                }
                hash_rvsdg_region_into(rvsdg, then_region, hasher)?;
                hash_rvsdg_region_into(rvsdg, else_region, hasher)?;
                hasher.write_u32(u32::from(output_idx));
                hasher.write_u8(u8::from(is_mem_token));
            }
            RvsdgNode::Theta {
                inputs_start,
                inputs_len,
                body_region,
                output_idx,
            } => {
                hasher.write_u8(9);
                hasher.write_u32(u32::from(inputs_len));
                let e_start = inputs_start as usize;
                for &inp in &rvsdg.edge_pool[e_start..e_start + inputs_len as usize] {
                    hasher.write_u32(rel(inp));
                }
                hash_rvsdg_region_into(rvsdg, body_region, hasher)?;
                hasher.write_u32(u32::from(output_idx));
            }
        }
    }

    let r_start = reg.results_start as usize;
    hasher.write_u32(u32::from(reg.results_len));
    for &res in &rvsdg.edge_pool[r_start..r_start + reg.results_len as usize] {
        hasher.write_u32(rel(res));
    }
    Ok(())
}

fn stratum_tag(s: LaminarStratum) -> u8 {
    match s {
        LaminarStratum::S0LoopScratch => 0,
        LaminarStratum::S0FrameLocal => 1,
        LaminarStratum::S1CallerDps => 2,
        LaminarStratum::S2PerceusReuse => 3,
        LaminarStratum::S3ColumnarSoa => 4,
    }
}

fn arith_tag(op: ArithOp) -> u8 {
    match op {
        ArithOp::AddCheckedU64 => 0,
        ArithOp::AddWrapU64 => 1,
        ArithOp::SubWrapU64 => 2,
        ArithOp::BitAndU64 => 3,
        ArithOp::ShlCheckedU64 => 4,
        ArithOp::EqU64 => 5,
    }
}

// ============================================================================
// ULSC `.rsk` (Rust Surface Skin) Binary Interchange Capsule (`SamKeightley/dekker` Bridge)
// ============================================================================

pub const RSK_CAPSULE_MAGIC: [u8; 8] = *b"ULSCRSK1";

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct RskExportEntry {
    pub symbol_name: String,
    pub syntax_bcast: Bcast128,
    pub rvsdg_bcast: Bcast128,
    pub demoted_s0_slots: u32,
}

/// Self-verifying binary capsule exchanged between `rust-werx` and Dekker's `ulsc-lens` `.rsk` skin.
#[derive(Clone, Eq, PartialEq, Debug)]
pub struct RskCapsule {
    pub crate_name: String,
    pub exports: Vec<RskExportEntry>,
}

impl RskCapsule {
    pub fn encode_canonical(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.exports.len() * 64);
        out.extend_from_slice(&RSK_CAPSULE_MAGIC);
        write_str(&mut out, &self.crate_name);
        out.extend_from_slice(&(self.exports.len() as u32).to_le_bytes());
        for exp in &self.exports {
            write_str(&mut out, &exp.symbol_name);
            out.extend_from_slice(&exp.syntax_bcast.hi.to_le_bytes());
            out.extend_from_slice(&exp.syntax_bcast.lo.to_le_bytes());
            out.extend_from_slice(&exp.rvsdg_bcast.hi.to_le_bytes());
            out.extend_from_slice(&exp.rvsdg_bcast.lo.to_le_bytes());
            out.extend_from_slice(&exp.demoted_s0_slots.to_le_bytes());
        }
        out
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 12 || bytes[..8] != RSK_CAPSULE_MAGIC {
            return Err("Invalid or truncated ULSC .rsk capsule magic header");
        }
        let mut cursor = 8usize;
        let crate_name = read_str(bytes, &mut cursor)?;
        let count = read_u32(bytes, &mut cursor)? as usize;
        if count > (bytes.len() - cursor) / 36 {
            return Err("Corrupted export count in .rsk capsule");
        }
        let mut exports = Vec::with_capacity(count);
        for _ in 0..count {
            let symbol_name = read_str(bytes, &mut cursor)?;
            let syn_hi = read_u64(bytes, &mut cursor)?;
            let syn_lo = read_u64(bytes, &mut cursor)?;
            let ir_hi = read_u64(bytes, &mut cursor)?;
            let ir_lo = read_u64(bytes, &mut cursor)?;
            let demoted_s0_slots = read_u32(bytes, &mut cursor)?;
            exports.push(RskExportEntry {
                symbol_name,
                syntax_bcast: Bcast128 {
                    hi: syn_hi,
                    lo: syn_lo,
                },
                rvsdg_bcast: Bcast128 {
                    hi: ir_hi,
                    lo: ir_lo,
                },
                demoted_s0_slots,
            });
        }
        if cursor != bytes.len() {
            return Err("Trailing unparsed bytes in .rsk capsule");
        }
        Ok(Self {
            crate_name,
            exports,
        })
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
    buf.extend_from_slice(b);
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, &'static str> {
    let slice = bytes
        .get(*cursor..*cursor + 4)
        .ok_or("Unexpected EOF reading u32")?;
    *cursor += 4;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, &'static str> {
    let slice = bytes
        .get(*cursor..*cursor + 8)
        .ok_or("Unexpected EOF reading u64")?;
    *cursor += 8;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

fn read_str(bytes: &[u8], cursor: &mut usize) -> Result<String, &'static str> {
    let len = read_u32(bytes, cursor)? as usize;
    let slice = bytes
        .get(*cursor..*cursor + len)
        .ok_or("Unexpected EOF reading UTF-8 string")?;
    *cursor += len;
    std::str::from_utf8(slice)
        .map(str::to_owned)
        .map_err(|_| "Invalid UTF-8 inside .rsk capsule")
}

/// Compiles an unmodified Rust function directly into a Dekker-consumable `.rsk` export entry.
pub fn compile_fn_to_rsk_entry(
    fn_name: &str,
    src: &str,
    rvsdg: &mut PlacementRvsdgStore,
) -> Result<RskExportEntry, &'static str> {
    let mut syms = SymbolInterner::new();
    let toks = lex_source(src, &mut syms);
    let mut parser = SoaParser::new(&toks);
    let fn_node = parser.parse_fn_def().map_err(|_| "SoA parse error")?;
    let syntax_bcast = hash_fn_alpha_invariant(&parser.store, &syms, fn_node)?;

    let report = xtrn_rvsdg::lower_unmodified_rust_fn(src, rvsdg)?;
    let rvsdg_bcast = hash_rvsdg_region(rvsdg, report.region)?;

    Ok(RskExportEntry {
        symbol_name: fn_name.to_owned(),
        syntax_bcast,
        rvsdg_bcast,
        demoted_s0_slots: report.demoted_box_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_invariant_bcast_ignores_local_renames_and_comments_but_catches_mutations() {
        let v1 = r#"
            fn step_energy(mass: u64, vel: u64) -> u64 {
                let scratch = Box(mass + vel);
                return *scratch - 3;
            }
        "#;
        let v2_renamed_and_commented = r#"
            /* Completely reformatted with renamed locals and nested /* block */ comments */
            fn step_energy(   m_0: u64 , v_1: u64 ) -> u64 {
                // Local `scratch` renamed to `laminar_slot`
                let laminar_slot = Box(m_0 + v_1);
                return *laminar_slot - 3;
            }
        "#;
        let v3_semantic_change = r#"
            fn step_energy(mass: u64, vel: u64) -> u64 {
                let scratch = Box(mass + vel);
                return *scratch - 4;
            }
        "#;

        let mut ir = PlacementRvsdgStore::new();
        let e1 = compile_fn_to_rsk_entry("step_energy", v1, &mut ir).expect("v1 compiles");
        let e2 = compile_fn_to_rsk_entry("step_energy", v2_renamed_and_commented, &mut ir)
            .expect("v2 compiles");
        let e3 = compile_fn_to_rsk_entry("step_energy", v3_semantic_change, &mut ir)
            .expect("v3 compiles");

        // Local renames, whitespace, and arena offset differences produce IDENTICAL 128-bit hashes!
        assert_eq!(e1.syntax_bcast, e2.syntax_bcast);
        assert_eq!(e1.rvsdg_bcast, e2.rvsdg_bcast);
        assert_eq!(e1.demoted_s0_slots, 1);

        // Changing `- 3` to `- 4` changes both lanes immediately
        assert_ne!(e1.syntax_bcast, e3.syntax_bcast);
        assert_ne!(e1.rvsdg_bcast, e3.rvsdg_bcast);
    }

    #[test]
    fn rsk_capsule_round_trips_and_rejects_corrupted_frames() {
        let mut ir = PlacementRvsdgStore::new();
        let entry = compile_fn_to_rsk_entry(
            "kernel_tick",
            "fn kernel_tick(x: u64) -> u64 { let b = Box(x + 9); return *b; }",
            &mut ir,
        )
        .expect("valid entry");

        let capsule = RskCapsule {
            crate_name: "core_uplift".to_owned(),
            exports: vec![entry],
        };
        let bytes = capsule.encode_canonical();
        let decoded = RskCapsule::decode_canonical(&bytes).expect("lossless .rsk decode");
        assert_eq!(capsule, decoded);

        // Flip magic byte and verify decoder rejects corrupted frame
        let mut bad = bytes.clone();
        bad[0] ^= 0xFF;
        assert!(RskCapsule::decode_canonical(&bad).is_err());

        // Truncate payload and verify EOF bounds safety
        assert!(RskCapsule::decode_canonical(&bytes[..bytes.len() - 3]).is_err());
    }
}
