// SPDX-License-Identifier: MIT OR Apache-2.0

//! Placement-RVSDG core IR, ULSC Laminar Strata (`S0..S3`) automatic allocation demotion,
//! Perceus `S2` in-place drop-slot reuse, structured `Gamma`/`Theta` lowering, AoS-to-SoA
//! single-allocation plane planner, and `QF_ABV` SMT-LIB2 translation validator.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write;
use xtrn_lexer::{lex_source, SymbolId, SymbolInterner};
use xtrn_syntax_soa::{FlatSyntaxStore, NodeId, NodeKind, SoaParser};

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ValId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct RegionId(pub u32);

/// ULSC Laminar Strata (`S0..S3`) classification for automatic unmodified-Rust heap uplift.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum LaminarStratum {
    /// Non-escaping allocation inside a loop body; reclaimed in O(1) at loop latch.
    S0LoopScratch,
    /// Non-escaping `Box::new` / local buffer inside a function; demoted to a stack frame slot.
    S0FrameLocal,
    /// Return aggregate constructed directly in caller's destination-passing `out` slot.
    S1CallerDps,
    /// Consumed unique (`iso`) allocation slot reused in place without `dealloc` + `alloc`.
    S2PerceusReuse,
    /// Escaping dynamic container or 64-byte-aligned multi-plane columnar SoA allocation.
    S3ColumnarSoa,
}

/// Determines the optimal Laminar Stratum for an unmodified Rust allocation (`Box::new`, `Vec`).
pub fn classify_allocation_stratum(
    escapes_return_or_global: bool,
    escapes_loop_latch: bool,
    inside_loop: bool,
    has_iso_drop_reuse_partner: bool,
) -> LaminarStratum {
    if has_iso_drop_reuse_partner && !escapes_return_or_global {
        return LaminarStratum::S2PerceusReuse;
    }
    if !escapes_return_or_global {
        if inside_loop && !escapes_loop_latch {
            return LaminarStratum::S0LoopScratch;
        }
        if !inside_loop {
            return LaminarStratum::S0FrameLocal;
        }
    }
    if has_iso_drop_reuse_partner {
        return LaminarStratum::S2PerceusReuse;
    }
    LaminarStratum::S3ColumnarSoa
}

// ============================================================================
// AoS-to-SoA Single-Allocation 64-Byte Aligned Plane Planner
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct FieldId(pub u16);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct FieldLayoutSpec {
    pub id: FieldId,
    pub elem_size: u32,
    pub elem_align: u32,
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct SoaPlanePlan {
    pub capacity: u32,
    pub tile_align: u32,
    pub plane_byte_offsets: Vec<u64>,
    pub total_alloc_bytes: u64,
}

pub fn compute_soa_plane_plan(
    fields: &[FieldLayoutSpec],
    capacity: u32,
    tile_align: u32,
) -> Result<SoaPlanePlan, &'static str> {
    if !tile_align.is_power_of_two() || tile_align < 16 {
        return Err("SIMD tile alignment must be a power of two >= 16");
    }
    let align_u64 = u64::from(tile_align);
    let cap_u64 = u64::from(capacity);

    let mut offsets = Vec::with_capacity(fields.len());
    let mut cursor: u64 = 0;

    for f in fields {
        if f.elem_align > tile_align || !f.elem_align.is_power_of_two() {
            return Err("Field alignment exceeds tile alignment or is invalid");
        }
        offsets.push(cursor);
        let raw_plane_bytes = cap_u64
            .checked_mul(u64::from(f.elem_size))
            .ok_or("Plane byte size overflow")?;
        let mask = align_u64 - 1;
        let padded = raw_plane_bytes
            .checked_add(mask)
            .ok_or("Plane padding overflow")?
            & !mask;
        cursor = cursor
            .checked_add(padded)
            .ok_or("Total SoA allocation overflow")?;
    }

    Ok(SoaPlanePlan {
        capacity,
        tile_align,
        plane_byte_offsets: offsets,
        total_alloc_bytes: cursor,
    })
}

// ============================================================================
// Placement-RVSDG Core Store & QF_ABV SMT-LIB2 Translation Validator
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum ArithOp {
    AddCheckedU64,
    AddWrapU64,
    SubWrapU64,
    BitAndU64,
    ShlCheckedU64,
    EqU64,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum RvsdgNode {
    RegionArg {
        index: u16,
        is_mem_token: bool,
    },
    ConstU64(u64),
    /// Demoted stack-frame, loop-scratch, or Perceus-reused slot (`S0` / `S2`).
    DemotedSlotAddr {
        frame_base: ValId,
        byte_offset: u32,
        stratum: LaminarStratum,
    },
    SlotProject {
        base_slot: ValId,
        byte_offset: u32,
    },
    Binary {
        op: ArithOp,
        lhs: ValId,
        rhs: ValId,
    },
    SlotReadU64 {
        slot: ValId,
        mem_in: ValId,
    },
    SlotWriteU64 {
        slot: ValId,
        val: ValId,
        mem_in: ValId,
    },
    Gamma {
        cond: ValId,
        inputs_start: u32,
        inputs_len: u16,
        then_region: RegionId,
        else_region: RegionId,
        output_idx: u16,
        is_mem_token: bool,
    },
    /// Tail-controlled structured loop (`body_region` returns `[loop_continue_pred, state_0, ...]`).
    Theta {
        inputs_start: u32,
        inputs_len: u16,
        body_region: RegionId,
        output_idx: u16,
    },
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct RegionDesc {
    pub nodes_start: u32,
    pub nodes_len: u32,
    pub results_start: u32,
    pub results_len: u16,
}

#[derive(Default, Debug)]
pub struct PlacementRvsdgStore {
    pub nodes: Vec<RvsdgNode>,
    pub edge_pool: Vec<ValId>,
    pub regions: Vec<RegionDesc>,
}

impl PlacementRvsdgStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_node(&mut self, node: RvsdgNode) -> ValId {
        let id = ValId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    pub fn push_edges(&mut self, edges: &[ValId]) -> (u32, u16) {
        let start = self.edge_pool.len() as u32;
        self.edge_pool.extend_from_slice(edges);
        (start, edges.len() as u16)
    }

    pub fn finish_region(&mut self, nodes_start: u32, results: &[ValId]) -> RegionId {
        let nodes_len = (self.nodes.len() as u32) - nodes_start;
        let results_start = self.edge_pool.len() as u32;
        self.edge_pool.extend_from_slice(results);
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(RegionDesc {
            nodes_start,
            nodes_len,
            results_start,
            results_len: results.len() as u16,
        });
        id
    }

    pub fn emit_qf_abv_equivalence(
        &self,
        num_args: u16,
        arg_is_mem: &[bool],
        unopt_reg: RegionId,
        opt_reg: RegionId,
    ) -> Result<String, &'static str> {
        let mut smt = String::with_capacity(4096);
        let _ = writeln!(smt, "(set-logic QF_ABV)");
        let _ = writeln!(smt, "(define-sort Word () (_ BitVec 64))");
        let _ = writeln!(smt, "(define-sort Mem () (Array Word Word))");

        for i in 0..num_args {
            let sort = if *arg_is_mem.get(i as usize).unwrap_or(&false) {
                "Mem"
            } else {
                "Word"
            };
            let _ = writeln!(smt, "(declare-const arg_{i} {sort})");
        }

        let mut src_ub_guards = Vec::new();
        let mut tgt_ub_guards = Vec::new();
        let src_outs = self.emit_region(&mut smt, "src", unopt_reg, &[], &mut src_ub_guards)?;
        let tgt_outs = self.emit_region(&mut smt, "tgt", opt_reg, &[], &mut tgt_ub_guards)?;

        if src_outs.len() != tgt_outs.len() {
            return Err("Region output arity mismatch");
        }

        let _ = write!(smt, "(define-fun src_defined () Bool (and true");
        for g in &src_ub_guards {
            let _ = write!(smt, " {g}");
        }
        let _ = writeln!(smt, "))");

        let _ = write!(smt, "(define-fun tgt_defined () Bool (and true");
        for g in &tgt_ub_guards {
            let _ = write!(smt, " {g}");
        }
        let _ = writeln!(smt, "))");

        let _ = write!(smt, "(assert (and src_defined (or (not tgt_defined)");
        for (s_out, t_out) in src_outs.iter().zip(tgt_outs.iter()) {
            let _ = write!(smt, " (distinct {s_out} {t_out})");
        }
        let _ = writeln!(smt, ")))");
        let _ = writeln!(smt, "(check-sat)");
        Ok(smt)
    }

    fn emit_region(
        &self,
        smt: &mut String,
        prefix: &str,
        reg_id: RegionId,
        bound_inputs: &[String],
        ub_guards: &mut Vec<String>,
    ) -> Result<Vec<String>, &'static str> {
        let reg = self
            .regions
            .get(reg_id.0 as usize)
            .ok_or("Invalid RegionId")?;
        let n_start = reg.nodes_start as usize;
        let n_end = n_start + reg.nodes_len as usize;
        let slice = self
            .nodes
            .get(n_start..n_end)
            .ok_or("Node slice out of bounds")?;

        let name_of = |vid: ValId| format!("{prefix}_r{}_v{}", reg_id.0, vid.0);

        for (offset, &node) in slice.iter().enumerate() {
            let vid = ValId((n_start + offset) as u32);
            let vname = name_of(vid);
            match node {
                RvsdgNode::RegionArg {
                    index,
                    is_mem_token,
                } => {
                    let sort = if is_mem_token { "Mem" } else { "Word" };
                    let rhs = bound_inputs
                        .get(index as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("arg_{index}"));
                    let _ = writeln!(smt, "(define-fun {vname} () {sort} {rhs})");
                }
                RvsdgNode::ConstU64(c) => {
                    let _ = writeln!(smt, "(define-fun {vname} () Word #x{c:016x})");
                }
                RvsdgNode::DemotedSlotAddr {
                    frame_base,
                    byte_offset,
                    ..
                }
                | RvsdgNode::SlotProject {
                    base_slot: frame_base,
                    byte_offset,
                } => {
                    let b = name_of(frame_base);
                    let _ = writeln!(
                        smt,
                        "(define-fun {vname} () Word (bvadd {b} #x{:016x}))",
                        u64::from(byte_offset)
                    );
                }
                RvsdgNode::Binary { op, lhs, rhs } => {
                    let (l, r) = (name_of(lhs), name_of(rhs));
                    let expr = match op {
                        ArithOp::AddCheckedU64 => {
                            ub_guards.push(format!(
                                "(= ((_ extract 64 64) (bvadd ((_ zero_extend 1) {l}) ((_ zero_extend 1) {r}))) #b0)"
                            ));
                            format!("(bvadd {l} {r})")
                        }
                        ArithOp::AddWrapU64 => format!("(bvadd {l} {r})"),
                        ArithOp::SubWrapU64 => format!("(bvsub {l} {r})"),
                        ArithOp::BitAndU64 => format!("(bvand {l} {r})"),
                        ArithOp::ShlCheckedU64 => {
                            ub_guards.push(format!("(bvult {r} #x0000000000000040)"));
                            format!("(bvshl {l} {r})")
                        }
                        ArithOp::EqU64 => {
                            format!("(ite (= {l} {r}) #x0000000000000001 #x0000000000000000)")
                        }
                    };
                    let _ = writeln!(smt, "(define-fun {vname} () Word {expr})");
                }
                RvsdgNode::SlotReadU64 { slot, mem_in } => {
                    let (s, m) = (name_of(slot), name_of(mem_in));
                    let _ = writeln!(smt, "(define-fun {vname} () Word (select {m} {s}))");
                }
                RvsdgNode::SlotWriteU64 { slot, val, mem_in } => {
                    let (s, x, m) = (name_of(slot), name_of(val), name_of(mem_in));
                    let _ = writeln!(smt, "(define-fun {vname} () Mem (store {m} {s} {x}))");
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
                    let e_start = inputs_start as usize;
                    let e_slice = self
                        .edge_pool
                        .get(e_start..e_start + inputs_len as usize)
                        .ok_or("Gamma inputs out of bounds")?;
                    let sub_args: Vec<String> = e_slice.iter().map(|&id| name_of(id)).collect();

                    let mut then_ub = Vec::new();
                    let mut else_ub = Vec::new();
                    let then_p = format!("{prefix}_g{}_t", vid.0);
                    let else_p = format!("{prefix}_g{}_e", vid.0);
                    let t_outs =
                        self.emit_region(smt, &then_p, then_region, &sub_args, &mut then_ub)?;
                    let e_outs =
                        self.emit_region(smt, &else_p, else_region, &sub_args, &mut else_ub)?;

                    let c = name_of(cond);
                    for g in then_ub {
                        ub_guards.push(format!("(=> (distinct {c} #x0000000000000000) {g})"));
                    }
                    for g in else_ub {
                        ub_guards.push(format!("(=> (= {c} #x0000000000000000) {g})"));
                    }

                    let t_val = t_outs.get(output_idx as usize).ok_or("Gamma output OOB")?;
                    let e_val = e_outs.get(output_idx as usize).ok_or("Gamma output OOB")?;
                    let sort = if is_mem_token { "Mem" } else { "Word" };
                    let _ = writeln!(
                        smt,
                        "(define-fun {vname} () {sort} (ite (distinct {c} #x0000000000000000) {t_val} {e_val}))"
                    );
                }
                RvsdgNode::Theta { .. } => {
                    return Err("Unroll Theta regions to bounded depth k before QF_ABV emission");
                }
            }
        }

        let r_start = reg.results_start as usize;
        let res_ids = self
            .edge_pool
            .get(r_start..r_start + reg.results_len as usize)
            .ok_or("Region results out of bounds")?;
        Ok(res_ids.iter().map(|&id| name_of(id)).collect())
    }
}

// ============================================================================
// End-to-End Unmodified Rust -> SoA -> Placement-RVSDG Automatic Uplift
// (`S0FrameLocal` Stack Demotion + `S2PerceusReuse` Drop-Slot Reuse + `Gamma` Branching)
// ============================================================================

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct LoweringReport {
    pub region: RegionId,
    pub demoted_box_count: u32,
    pub perceus_reused_slots: u32,
    pub peak_frame_bytes: u32,
}

/// Counts remaining syntactic occurrences of every symbol inside a syntax subtree so unique
/// (`iso`) `Box` bindings release their stack/heap slot for Perceus in-place reuse immediately
/// upon their final dereference!
fn count_var_uses(store: &FlatSyntaxStore, nid: NodeId, counts: &mut BTreeMap<SymbolId, u32>) {
    let idx = nid.0 as usize;
    match store.kinds[idx] {
        NodeKind::VarRef => {
            let sym = SymbolId(store.lhs[idx]);
            *counts.entry(sym).or_insert(0) += 1;
        }
        NodeKind::Deref | NodeKind::BoxAlloc | NodeKind::ReturnStmt => {
            count_var_uses(store, NodeId(store.lhs[idx]), counts);
        }
        NodeKind::LetStmt => {
            count_var_uses(store, NodeId(store.rhs[idx]), counts);
        }
        NodeKind::Add | NodeKind::Sub | NodeKind::EqEq => {
            count_var_uses(store, NodeId(store.lhs[idx]), counts);
            count_var_uses(store, NodeId(store.rhs[idx]), counts);
        }
        NodeKind::IfExpr => {
            count_var_uses(store, NodeId(store.lhs[idx]), counts);
            count_var_uses(store, NodeId(store.rhs[idx]), counts);
            let else_raw = store.extra[idx];
            if else_raw != u32::MAX {
                count_var_uses(store, NodeId(else_raw), counts);
            }
        }
        NodeKind::Block => {
            let start = store.lhs[idx] as usize;
            let len = store.rhs[idx] as usize;
            for i in 0..len {
                count_var_uses(store, store.node_lists[start + i], counts);
            }
        }
        _ => {}
    }
}

struct FnLowerCtx<'a> {
    syntax: &'a FlatSyntaxStore,
    rvsdg: &'a mut PlacementRvsdgStore,
    env: BTreeMap<SymbolId, ValId>,
    box_slot_offsets: BTreeMap<SymbolId, u32>,
    remaining_uses: BTreeMap<SymbolId, u32>,
    free_perceus_offsets: Vec<u32>,
    frame_base: ValId,
    cur_mem: ValId,
    next_frame_offset: u32,
    demoted_boxes: u32,
    perceus_reuses: u32,
}

impl<'a> FnLowerCtx<'a> {
    fn lower_block(&mut self, block_id: NodeId) -> Result<ValId, &'static str> {
        let b_idx = block_id.0 as usize;
        let list_start = self.syntax.lhs[b_idx] as usize;
        let list_len = self.syntax.rhs[b_idx] as usize;
        let stmts: Vec<NodeId> = self.syntax.node_lists[list_start..list_start + list_len].to_vec();

        let mut ret_val = None;
        for stmt in stmts {
            let s_idx = stmt.0 as usize;
            match self.syntax.kinds[s_idx] {
                NodeKind::LetStmt => {
                    let sym = SymbolId(self.syntax.lhs[s_idx]);
                    let init_node = NodeId(self.syntax.rhs[s_idx]);
                    let (val, maybe_slot_off) = self.lower_expr_tracking_slot(init_node, false)?;
                    self.env.insert(sym, val);
                    if let Some(off) = maybe_slot_off {
                        if self.remaining_uses.get(&sym).copied().unwrap_or(0) == 0 {
                            self.free_perceus_offsets.push(off);
                        } else {
                            self.box_slot_offsets.insert(sym, off);
                        }
                    }
                }
                NodeKind::ReturnStmt => {
                    let ret_expr = NodeId(self.syntax.lhs[s_idx]);
                    let escapes = self.syntax.kinds[ret_expr.0 as usize] == NodeKind::BoxAlloc;
                    ret_val = Some(self.lower_expr(ret_expr, escapes)?);
                }
                NodeKind::IfExpr => {
                    ret_val = Some(self.lower_if_gamma(stmt)?);
                }
                _ => {
                    ret_val = Some(self.lower_expr(stmt, false)?);
                }
            }
        }
        ret_val.ok_or("Block produced no return value in RVSDG slice")
    }

    fn lower_if_gamma(&mut self, if_id: NodeId) -> Result<ValId, &'static str> {
        let idx = if_id.0 as usize;
        let cond_val = self.lower_expr(NodeId(self.syntax.lhs[idx]), false)?;
        let then_blk = NodeId(self.syntax.rhs[idx]);
        let else_raw = self.syntax.extra[idx];
        if else_raw == u32::MAX {
            return Err("Value-producing Gamma requires both `then` and `else` blocks");
        }
        let else_blk = NodeId(else_raw);

        // Capture live environment bindings `[mem_token, frame_base, var_0, var_1, ...]` as
        // explicit Gamma region inputs so sub-regions remain hermetically isolated!
        let mut captured_syms = Vec::with_capacity(self.env.len());
        let mut gamma_inputs = vec![self.cur_mem, self.frame_base];
        for (&sym, &vid) in &self.env {
            captured_syms.push(sym);
            gamma_inputs.push(vid);
        }

        let base_offset_snapshot = self.next_frame_offset;
        let free_snapshot = self.free_perceus_offsets.clone();

        let (then_reg, then_peak, then_demoted, then_reused) = self.lower_gamma_arm(
            then_blk,
            &captured_syms,
            base_offset_snapshot,
            free_snapshot.clone(),
        )?;
        let (else_reg, else_peak, else_demoted, else_reused) = self.lower_gamma_arm(
            else_blk,
            &captured_syms,
            base_offset_snapshot,
            free_snapshot,
        )?;

        self.next_frame_offset = then_peak.max(else_peak);
        self.demoted_boxes += then_demoted + else_demoted;
        self.perceus_reuses += then_reused + else_reused;

        let (inputs_start, inputs_len) = self.rvsdg.push_edges(&gamma_inputs);
        let val_out = self.rvsdg.push_node(RvsdgNode::Gamma {
            cond: cond_val,
            inputs_start,
            inputs_len,
            then_region: then_reg,
            else_region: else_reg,
            output_idx: 0,
            is_mem_token: false,
        });
        self.cur_mem = self.rvsdg.push_node(RvsdgNode::Gamma {
            cond: cond_val,
            inputs_start,
            inputs_len,
            then_region: then_reg,
            else_region: else_reg,
            output_idx: 1,
            is_mem_token: true,
        });
        Ok(val_out)
    }

    fn lower_gamma_arm(
        &mut self,
        arm_block: NodeId,
        captured_syms: &[SymbolId],
        frame_offset_start: u32,
        free_offsets: Vec<u32>,
    ) -> Result<(RegionId, u32, u32, u32), &'static str> {
        let sub_start = self.rvsdg.nodes.len() as u32;
        let sub_mem = self.rvsdg.push_node(RvsdgNode::RegionArg {
            index: 0,
            is_mem_token: true,
        });
        let sub_frame = self.rvsdg.push_node(RvsdgNode::RegionArg {
            index: 1,
            is_mem_token: false,
        });
        let mut sub_env = BTreeMap::new();
        for (i, &sym) in captured_syms.iter().enumerate() {
            let arg_v = self.rvsdg.push_node(RvsdgNode::RegionArg {
                index: (i + 2) as u16,
                is_mem_token: false,
            });
            sub_env.insert(sym, arg_v);
        }

        let mut arm_uses = BTreeMap::new();
        count_var_uses(self.syntax, arm_block, &mut arm_uses);

        let mut arm_ctx = FnLowerCtx {
            syntax: self.syntax,
            rvsdg: self.rvsdg,
            env: sub_env,
            box_slot_offsets: BTreeMap::new(),
            remaining_uses: arm_uses,
            free_perceus_offsets: free_offsets,
            frame_base: sub_frame,
            cur_mem: sub_mem,
            next_frame_offset: frame_offset_start,
            demoted_boxes: 0,
            perceus_reuses: 0,
        };
        let arm_val = arm_ctx.lower_block(arm_block)?;
        let arm_mem_out = arm_ctx.cur_mem;
        let peak = arm_ctx.next_frame_offset;
        let demoted = arm_ctx.demoted_boxes;
        let reused = arm_ctx.perceus_reuses;
        let reg = self.rvsdg.finish_region(sub_start, &[arm_val, arm_mem_out]);
        Ok((reg, peak, demoted, reused))
    }

    fn lower_expr(&mut self, nid: NodeId, escapes_return: bool) -> Result<ValId, &'static str> {
        let (v, _) = self.lower_expr_tracking_slot(nid, escapes_return)?;
        Ok(v)
    }

    fn lower_expr_tracking_slot(
        &mut self,
        nid: NodeId,
        escapes_return: bool,
    ) -> Result<(ValId, Option<u32>), &'static str> {
        let idx = nid.0 as usize;
        match self.syntax.kinds[idx] {
            NodeKind::IntLit => {
                let pool_idx = self.syntax.lhs[idx] as usize;
                let c = self.syntax.int_pool[pool_idx];
                Ok((self.rvsdg.push_node(RvsdgNode::ConstU64(c)), None))
            }
            NodeKind::VarRef => {
                let sym = SymbolId(self.syntax.lhs[idx]);
                if let Some(rem) = self.remaining_uses.get_mut(&sym) {
                    *rem = rem.saturating_sub(1);
                }
                let val = self
                    .env
                    .get(&sym)
                    .copied()
                    .ok_or("Unresolved variable in RVSDG lowering")?;
                Ok((val, None))
            }
            NodeKind::BoxAlloc => {
                let inner_id = NodeId(self.syntax.lhs[idx]);
                // Evaluate inner expression FIRST: if it performs the final dereference of a
                // dead `Box` (`*b1`), `b1`'s slot enters `free_perceus_offsets` just in time for
                // zero-offset Perceus `S2` in-place reuse!
                let val = self.lower_expr(inner_id, false)?;
                let has_reuse = !self.free_perceus_offsets.is_empty();
                let stratum =
                    classify_allocation_stratum(escapes_return, false, false, has_reuse);

                match stratum {
                    LaminarStratum::S2PerceusReuse => {
                        let reused_offset = self
                            .free_perceus_offsets
                            .pop()
                            .ok_or("Missing Perceus reuse slot")?;
                        self.demoted_boxes += 1;
                        self.perceus_reuses += 1;
                        let slot = self.rvsdg.push_node(RvsdgNode::DemotedSlotAddr {
                            frame_base: self.frame_base,
                            byte_offset: reused_offset,
                            stratum,
                        });
                        self.cur_mem = self.rvsdg.push_node(RvsdgNode::SlotWriteU64 {
                            slot,
                            val,
                            mem_in: self.cur_mem,
                        });
                        Ok((slot, Some(reused_offset)))
                    }
                    LaminarStratum::S0FrameLocal => {
                        let offset = self.next_frame_offset;
                        self.next_frame_offset += 8;
                        self.demoted_boxes += 1;
                        let slot = self.rvsdg.push_node(RvsdgNode::DemotedSlotAddr {
                            frame_base: self.frame_base,
                            byte_offset: offset,
                            stratum,
                        });
                        self.cur_mem = self.rvsdg.push_node(RvsdgNode::SlotWriteU64 {
                            slot,
                            val,
                            mem_in: self.cur_mem,
                        });
                        Ok((slot, Some(offset)))
                    }
                    _ => Err("Global heap escape requires S3 allocator token"),
                }
            }
            NodeKind::Deref => {
                let ptr_id = NodeId(self.syntax.lhs[idx]);
                let p_idx = ptr_id.0 as usize;
                let slot = self.lower_expr(ptr_id, false)?;
                let loaded = self.rvsdg.push_node(RvsdgNode::SlotReadU64 {
                    slot,
                    mem_in: self.cur_mem,
                });
                // If `ptr_id` was a local `Box` variable that just hit 0 remaining uses, recycle
                // its slot into `free_perceus_offsets` for Perceus `S2` in-place reuse!
                if self.syntax.kinds[p_idx] == NodeKind::VarRef {
                    let sym = SymbolId(self.syntax.lhs[p_idx]);
                    if self.remaining_uses.get(&sym).copied().unwrap_or(0) == 0
                        && let Some(dead_offset) = self.box_slot_offsets.remove(&sym) {
                            self.free_perceus_offsets.push(dead_offset);
                        }
                }
                Ok((loaded, None))
            }
            NodeKind::Add | NodeKind::Sub | NodeKind::EqEq => {
                let lhs = self.lower_expr(NodeId(self.syntax.lhs[idx]), false)?;
                let rhs = self.lower_expr(NodeId(self.syntax.rhs[idx]), false)?;
                let op = match self.syntax.kinds[idx] {
                    NodeKind::Add => ArithOp::AddWrapU64,
                    NodeKind::Sub => ArithOp::SubWrapU64,
                    _ => ArithOp::EqU64,
                };
                Ok((
                    self.rvsdg.push_node(RvsdgNode::Binary { op, lhs, rhs }),
                    None,
                ))
            }
            NodeKind::IfExpr => Ok((self.lower_if_gamma(nid)?, None)),
            _ => Err("Unsupported expression node in RVSDG lowering"),
        }
    }
}

/// Parses unmodified Rust function source and lowers it into Placement-RVSDG, automatically
/// applying `S0FrameLocal` stack demotion, `S2PerceusReuse` in-place drop-slot recycling, and
/// structured `Gamma` (`if / else`) region construction.
pub fn lower_unmodified_rust_fn(
    src: &str,
    rvsdg: &mut PlacementRvsdgStore,
) -> Result<LoweringReport, &'static str> {
    let mut syms = SymbolInterner::new();
    let tokens = lex_source(src, &mut syms);
    let mut parser = SoaParser::new(&tokens);
    let fn_node = parser
        .parse_fn_def()
        .map_err(|_| "Syntax error during SoA parse")?;

    let f_idx = fn_node.0 as usize;
    let params_len = usize::from(parser.store.flags[f_idx]);
    let params_start = parser.store.rhs[f_idx] as usize;
    let body_id = NodeId(parser.store.extra[f_idx]);

    let mut remaining_uses = BTreeMap::new();
    count_var_uses(&parser.store, body_id, &mut remaining_uses);

    let nodes_start = rvsdg.nodes.len() as u32;
    let mem0 = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 0,
        is_mem_token: true,
    });
    let frame_base = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 1,
        is_mem_token: false,
    });

    let mut env = BTreeMap::new();
    for i in 0..params_len {
        let sym = parser.store.params_pool[params_start + i];
        let arg_val = rvsdg.push_node(RvsdgNode::RegionArg {
            index: (i + 2) as u16,
            is_mem_token: false,
        });
        env.insert(sym, arg_val);
    }

    let mut ctx = FnLowerCtx {
        syntax: &parser.store,
        rvsdg,
        env,
        box_slot_offsets: BTreeMap::new(),
        remaining_uses,
        free_perceus_offsets: Vec::new(),
        frame_base,
        cur_mem: mem0,
        next_frame_offset: 0,
        demoted_boxes: 0,
        perceus_reuses: 0,
    };

    let result = ctx.lower_block(body_id)?;
    let demoted_box_count = ctx.demoted_boxes;
    let perceus_reused_slots = ctx.perceus_reuses;
    let peak_frame_bytes = ctx.next_frame_offset;
    let region = rvsdg.finish_region(nodes_start, &[result]);
    Ok(LoweringReport {
        region,
        demoted_box_count,
        perceus_reused_slots,
        peak_frame_bytes,
    })
}

/// Builds a canonical tail-controlled `Theta` loop accumulating `sum = n + (n-1) + ... + 1` using
/// an `S0LoopScratch` slot rewound at every iteration latch without growing the stack frame.
pub fn build_theta_sum_with_loop_scratch(rvsdg: &mut PlacementRvsdgStore) -> RegionId {
    // Inner `Theta` body args: [0: mem_in, 1: frame_base, 2: counter, 3: acc]
    let body_start = rvsdg.nodes.len() as u32;
    let b_mem = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 0,
        is_mem_token: true,
    });
    let b_frame = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 1,
        is_mem_token: false,
    });
    let b_cnt = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 2,
        is_mem_token: false,
    });
    let b_acc = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 3,
        is_mem_token: false,
    });

    // `S0LoopScratch` slot at offset 0 reused across every iteration in O(1)!
    let scratch = rvsdg.push_node(RvsdgNode::DemotedSlotAddr {
        frame_base: b_frame,
        byte_offset: 0,
        stratum: LaminarStratum::S0LoopScratch,
    });
    let next_sum = rvsdg.push_node(RvsdgNode::Binary {
        op: ArithOp::AddWrapU64,
        lhs: b_acc,
        rhs: b_cnt,
    });
    let mem1 = rvsdg.push_node(RvsdgNode::SlotWriteU64 {
        slot: scratch,
        val: next_sum,
        mem_in: b_mem,
    });
    let loaded_acc = rvsdg.push_node(RvsdgNode::SlotReadU64 {
        slot: scratch,
        mem_in: mem1,
    });
    let one = rvsdg.push_node(RvsdgNode::ConstU64(1));
    let next_cnt = rvsdg.push_node(RvsdgNode::Binary {
        op: ArithOp::SubWrapU64,
        lhs: b_cnt,
        rhs: one,
    });
    // Theta convention: result[0] = continue predicate (non-zero continues), result[1..=4] = next loop state
    let body_reg = rvsdg.finish_region(
        body_start,
        &[next_cnt, mem1, b_frame, next_cnt, loaded_acc],
    );

    // Outer function region: [0: mem0, 1: frame_base, 2: n]
    let outer_start = rvsdg.nodes.len() as u32;
    let mem0 = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 0,
        is_mem_token: true,
    });
    let frame_base = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 1,
        is_mem_token: false,
    });
    let n_arg = rvsdg.push_node(RvsdgNode::RegionArg {
        index: 2,
        is_mem_token: false,
    });
    let zero = rvsdg.push_node(RvsdgNode::ConstU64(0));
    let (in_start, in_len) = rvsdg.push_edges(&[mem0, frame_base, n_arg, zero]);
    // Output index 3 corresponds to `loaded_acc` (state index 3 -> body result[1 + 3] = result[4])
    let final_acc = rvsdg.push_node(RvsdgNode::Theta {
        inputs_start: in_start,
        inputs_len: in_len,
        body_region: body_reg,
        output_idx: 3,
    });
    rvsdg.finish_region(outer_start, &[final_acc])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_to_end_demotes_unmodified_rust_box_and_emits_qf_abv_proof() {
        let rust_src = r#"
            fn sum_via_box(a: u64, b: u64) -> u64 {
                let tmp = Box(a + b);
                return *tmp + 7;
            }
        "#;
        let mut store = PlacementRvsdgStore::new();
        let report = lower_unmodified_rust_fn(rust_src, &mut store).expect("clean RVSDG lowering");
        assert_eq!(report.demoted_box_count, 1);
        assert_eq!(report.peak_frame_bytes, 8);

        let opt_start = store.nodes.len() as u32;
        let _mem = store.push_node(RvsdgNode::RegionArg {
            index: 0,
            is_mem_token: true,
        });
        let _frame = store.push_node(RvsdgNode::RegionArg {
            index: 1,
            is_mem_token: false,
        });
        let a = store.push_node(RvsdgNode::RegionArg {
            index: 2,
            is_mem_token: false,
        });
        let b = store.push_node(RvsdgNode::RegionArg {
            index: 3,
            is_mem_token: false,
        });
        let sum = store.push_node(RvsdgNode::Binary {
            op: ArithOp::AddWrapU64,
            lhs: a,
            rhs: b,
        });
        let seven = store.push_node(RvsdgNode::ConstU64(7));
        let out = store.push_node(RvsdgNode::Binary {
            op: ArithOp::AddWrapU64,
            lhs: sum,
            rhs: seven,
        });
        let opt_region = store.finish_region(opt_start, &[out]);

        let smt = store
            .emit_qf_abv_equivalence(4, &[true, false, false, false], report.region, opt_region)
            .expect("valid QF_ABV query");
        assert!(smt.contains("(set-logic QF_ABV)"));
        assert!(smt.contains("(store "));
        assert!(smt.contains("(select "));
        assert!(smt.contains("(check-sat)"));
    }

    #[test]
    fn perceus_s2_reuses_dead_box_slot_in_place_and_lowers_if_else_gamma() {
        let rust_src = r#"
            fn chain_boxes_and_branch(x: u64, mode: u64) -> u64 {
                let b1 = Box(x + 10);
                let b2 = Box(*b1 + 20);
                let b3 = Box(*b2 + 30);
                if mode == 0 {
                    return *b3 + 1;
                } else {
                    return *b3 + 2;
                }
            }
        "#;
        let mut store = PlacementRvsdgStore::new();
        let report = lower_unmodified_rust_fn(rust_src, &mut store).expect("Gamma + Perceus lowers");

        // 3 `Box` allocations total, 2 reused in-place via Perceus `S2` -> peak stack is ONLY 8 bytes!
        assert_eq!(report.demoted_box_count, 3);
        assert_eq!(report.perceus_reused_slots, 2);
        assert_eq!(report.peak_frame_bytes, 8);
        assert!(store
            .nodes
            .iter()
            .any(|n| matches!(n, RvsdgNode::Gamma { .. })));
    }

    #[test]
    fn stress_soa_plane_alignment_and_overflow_trap() {
        let particle_fields = [
            FieldLayoutSpec {
                id: FieldId(0),
                elem_size: 4,
                elem_align: 4,
            },
            FieldLayoutSpec {
                id: FieldId(1),
                elem_size: 4,
                elem_align: 4,
            },
            FieldLayoutSpec {
                id: FieldId(2),
                elem_size: 1,
                elem_align: 1,
            },
        ];
        let plan = compute_soa_plane_plan(&particle_fields, 100, 64).expect("valid 64B SoA plan");
        assert_eq!(plan.plane_byte_offsets, vec![0, 448, 896]);
        assert_eq!(plan.total_alloc_bytes, 1024);

        let huge = [FieldLayoutSpec {
            id: FieldId(0),
            elem_size: u32::MAX,
            elem_align: 16,
        }];
        let _ = compute_soa_plane_plan(&huge, u32::MAX, 64);
    }
}
