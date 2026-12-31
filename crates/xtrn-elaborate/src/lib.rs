// SPDX-License-Identifier: MIT OR Apache-2.0

//! High-speed Proof-Carrying Elaboration (PCE) typechecker, ordered autoderef/coercion solver,
//! pre-indexed trait witness synthesizer, and Tier-A linearity/view bitmask elaborator.
//!
//! Every `PceUnit` emitted by `werx-elaborate` is immediately verified in O(N) linear time by
//! `werx-pce-kernel` before lowering to Placement-RVSDG.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use xtrn_lexer::{lex_source, SymbolId, SymbolInterner};
use xtrn_pce_kernel::{
    BorrowCertificate, CoreAdjStep, ImplHeader, KernelError, OriginId, PceKernelEnv,
    RegionJoinMask, TraitId, TraitPredicate, TraitWitnessNode, TypeId, TypeKind, WitnessId,
};
use xtrn_syntax_soa::{FlatSyntaxStore, NodeId, NodeKind, SoaParser};

pub const PRIM_UNIT: u16 = 0;
pub const PRIM_BOOL: u16 = 1;
pub const PRIM_U64: u16 = 2;
pub const BOX_ADT_DEF_ID: u32 = 1;

pub const TRAIT_DEREF: TraitId = TraitId(1);
pub const TRAIT_DEREF_MUT: TraitId = TraitId(2);
pub const TRAIT_UNSIZE: TraitId = TraitId(3);

#[derive(Clone, Eq, PartialEq, Debug)]
pub enum ElaborateError {
    ParseFailed,
    UnboundVariable,
    TypeMismatch { expected: TypeId, found: TypeId },
    TraitObligationUnsatisfied { self_ty: TypeId, trait_id: TraitId },
    TraitRecursionLimitExceeded,
    UseAfterLinearMove { slot_bit: u8 },
    UnconsumedLinearBinding { remaining_mask: u64 },
    KernelRejected(KernelError),
}

#[derive(Clone, Eq, PartialEq, Debug)]
pub struct RecordedAdjustment {
    pub node: NodeId,
    pub src_ty: TypeId,
    pub dst_ty: TypeId,
    pub steps: Vec<CoreAdjStep>,
}

/// Self-contained Proof-Carrying Elaboration certificate for a compiled Rust function.
#[derive(Clone, Debug)]
pub struct PceUnit {
    pub types: Vec<TypeKind>,
    pub impl_headers: Vec<ImplHeader>,
    pub impl_predicates: Vec<TraitPredicate>,
    pub witnesses: Vec<TraitWitnessNode>,
    pub witness_children: Vec<WitnessId>,
    pub join_masks: Vec<RegionJoinMask>,
    pub node_types: BTreeMap<NodeId, TypeId>,
    pub adjustments: Vec<RecordedAdjustment>,
    pub provenance_pinned_coercions: usize,
    pub return_ty: TypeId,
}

impl PceUnit {
    /// Verifies all trait witness DAGs, coercion chains, and structured borrow/linearity bitmasks
    /// through the trusted O(N) `werx-pce-kernel`.
    pub fn verify_with_kernel(&self) -> Result<(), KernelError> {
        let env = PceKernelEnv {
            types: &self.types,
            deref_trait: TRAIT_DEREF,
            deref_mut_trait: TRAIT_DEREF_MUT,
            unsize_trait: TRAIT_UNSIZE,
            impl_headers: &self.impl_headers,
            impl_predicates: &self.impl_predicates,
            witnesses: &self.witnesses,
            witness_children: &self.witness_children,
            join_masks: &self.join_masks,
            bitset_words: &[],
            seed_loans: &[],
            subset_edges: &[],
            invalidations: &[],
        };

        env.verify_all_witnesses()?;

        let find_ty = |target: TypeKind| -> Result<TypeId, KernelError> {
            self.types
                .iter()
                .position(|&k| k == target)
                .map(|idx| TypeId(idx as u32))
                .ok_or(KernelError::OutOfBoundsIndex)
        };

        for adj in &self.adjustments {
            let verified_dst = env.verify_adj_chain(
                adj.src_ty,
                &adj.steps,
                |origin, mutable, inner| {
                    find_ty(TypeKind::Ref {
                        origin,
                        mutable,
                        inner,
                    })
                },
                |mutable, inner| find_ty(TypeKind::RawPtr { mutable, inner }),
                |trait_id| find_ty(TypeKind::DynTrait { trait_id }),
                |sig_id| find_ty(TypeKind::FnPtr { sig_id }),
            )?;
            if verified_dst != adj.dst_ty {
                return Err(KernelError::OutOfBoundsIndex);
            }
        }

        let cert = BorrowCertificate::StructuredBitmask {
            joins_start: 0,
            joins_len: self.join_masks.len() as u32,
        };
        env.verify_borrow_cert(&cert)
    }
}

#[derive(Copy, Clone, Debug)]
struct LocalBinding {
    ty: TypeId,
    linear_bit: Option<u8>,
}

/// Stateful Proof-Carrying Elaborator with pre-indexed trait discrimination lookup.
#[derive(Debug)]
pub struct Elaborator {
    types: Vec<TypeKind>,
    type_args_pool: Vec<TypeId>,
    impl_headers: Vec<ImplHeader>,
    impl_predicates: Vec<TraitPredicate>,
    impl_index: BTreeMap<(TraitId, TypeId), u32>,
    witnesses: Vec<TraitWitnessNode>,
    witness_children: Vec<WitnessId>,
    witness_cache: BTreeMap<(TypeId, TraitId), WitnessId>,
    join_masks: Vec<RegionJoinMask>,
    adjustments: Vec<RecordedAdjustment>,
    node_types: BTreeMap<NodeId, TypeId>,
    provenance_pinned_coercions: usize,
    next_origin: u32,
    pub ty_never: TypeId,
    pub ty_unit: TypeId,
    pub ty_bool: TypeId,
    pub ty_u64: TypeId,
}

impl Default for Elaborator {
    fn default() -> Self {
        Self::new()
    }
}

impl Elaborator {
    pub fn new() -> Self {
        let mut elab = Self {
            types: Vec::new(),
            type_args_pool: Vec::new(),
            impl_headers: Vec::new(),
            impl_predicates: Vec::new(),
            impl_index: BTreeMap::new(),
            witnesses: Vec::new(),
            witness_children: Vec::new(),
            witness_cache: BTreeMap::new(),
            join_masks: Vec::new(),
            adjustments: Vec::new(),
            node_types: BTreeMap::new(),
            provenance_pinned_coercions: 0,
            next_origin: 1,
            ty_never: TypeId(0),
            ty_unit: TypeId(0),
            ty_bool: TypeId(0),
            ty_u64: TypeId(0),
        };
        elab.ty_never = elab.intern_type(TypeKind::Never);
        elab.ty_unit = elab.intern_type(TypeKind::Prim(PRIM_UNIT));
        elab.ty_bool = elab.intern_type(TypeKind::Prim(PRIM_BOOL));
        elab.ty_u64 = elab.intern_type(TypeKind::Prim(PRIM_U64));
        elab
    }

    pub fn intern_type(&mut self, kind: TypeKind) -> TypeId {
        if let Some(pos) = self.types.iter().position(|&k| k == kind) {
            return TypeId(pos as u32);
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(kind);
        id
    }

    /// Interns `Box<inner>` and automatically registers `impl Deref<Target = inner> for Box<inner>`.
    pub fn intern_box_type(&mut self, inner: TypeId) -> TypeId {
        for (idx, kind) in self.types.iter().enumerate() {
            if let TypeKind::Adt {
                def_id: BOX_ADT_DEF_ID,
                args_start,
                args_len: 1,
            } = *kind
                && self.type_args_pool[args_start as usize] == inner {
                    return TypeId(idx as u32);
                }
        }
        let args_start = self.type_args_pool.len() as u32;
        self.type_args_pool.push(inner);
        let box_ty = self.intern_type(TypeKind::Adt {
            def_id: BOX_ADT_DEF_ID,
            args_start,
            args_len: 1,
        });
        self.register_impl(TRAIT_DEREF, box_ty, Some(inner), &[]);
        self.register_impl(TRAIT_DEREF_MUT, box_ty, Some(inner), &[]);
        box_ty
    }

    pub fn register_impl(
        &mut self,
        trait_id: TraitId,
        self_ty: TypeId,
        assoc_target_ty: Option<TypeId>,
        required: &[TraitPredicate],
    ) -> u32 {
        if let Some(&existing) = self.impl_index.get(&(trait_id, self_ty)) {
            return existing;
        }
        let p_start = self.impl_predicates.len() as u32;
        self.impl_predicates.extend_from_slice(required);
        let impl_id = self.impl_headers.len() as u32;
        self.impl_headers.push(ImplHeader {
            trait_id,
            self_ty,
            assoc_target_ty,
            required_predicates_start: p_start,
            required_predicates_len: required.len() as u16,
        });
        self.impl_index.insert((trait_id, self_ty), impl_id);
        impl_id
    }

    pub fn fresh_origin(&mut self) -> OriginId {
        let id = OriginId(self.next_origin);
        self.next_origin += 1;
        id
    }

    /// Synthesizes a topologically sorted `TraitWitnessNode` (`child_wid < parent_wid`) within
    /// `max_depth` steps.
    pub fn prove_trait(
        &mut self,
        self_ty: TypeId,
        trait_id: TraitId,
        max_depth: u32,
    ) -> Result<WitnessId, ElaborateError> {
        if let Some(&cached) = self.witness_cache.get(&(self_ty, trait_id)) {
            return Ok(cached);
        }
        if max_depth == 0 {
            return Err(ElaborateError::TraitRecursionLimitExceeded);
        }
        let &impl_id = self.impl_index.get(&(trait_id, self_ty)).ok_or(
            ElaborateError::TraitObligationUnsatisfied { self_ty, trait_id },
        )?;
        let header = self.impl_headers[impl_id as usize];
        let p_start = header.required_predicates_start as usize;
        let p_len = header.required_predicates_len as usize;
        let reqs: Vec<TraitPredicate> = self.impl_predicates[p_start..p_start + p_len].to_vec();

        let mut child_wids = Vec::with_capacity(reqs.len());
        for req in reqs {
            let child = self.prove_trait(req.self_ty, req.trait_id, max_depth - 1)?;
            child_wids.push(child);
        }

        let c_start = self.witness_children.len() as u32;
        self.witness_children.extend_from_slice(&child_wids);
        let wid = WitnessId(self.witnesses.len() as u32);
        self.witnesses.push(TraitWitnessNode {
            impl_id,
            proven_self_ty: self_ty,
            proven_trait_id: trait_id,
            assoc_ty: header.assoc_target_ty,
            children_start: c_start,
            children_len: child_wids.len() as u16,
        });
        self.witness_cache.insert((self_ty, trait_id), wid);
        Ok(wid)
    }

    /// Synthesizes minimal-depth autoderef, autoref, pointer-cast, and `!` coercion chains.
    /// Pins raw-pointer provenance whenever `CoreAdjStep::RefToRawPtr` is emitted.
    pub fn synthesize_coercion(
        &mut self,
        src_ty: TypeId,
        dst_ty: TypeId,
        max_deref_steps: usize,
    ) -> Result<Vec<CoreAdjStep>, ElaborateError> {
        if src_ty == dst_ty {
            return Ok(Vec::new());
        }
        if self.types[src_ty.0 as usize] == TypeKind::Never {
            return Ok(vec![CoreAdjStep::NeverCoerce { target_ty: dst_ty }]);
        }

        let mut cur_ty = src_ty;
        let mut prefix_steps = Vec::new();

        for _ in 0..=max_deref_steps {
            if cur_ty == dst_ty {
                return Ok(prefix_steps);
            }

            let cur_kind = self.types[cur_ty.0 as usize];
            let dst_kind = self.types[dst_ty.0 as usize];

            match (cur_kind, dst_kind) {
                (
                    TypeKind::Ref {
                        mutable: true,
                        inner: s_in,
                        ..
                    },
                    TypeKind::Ref {
                        origin: t_orig,
                        mutable: false,
                        inner: d_in,
                    },
                ) if s_in == d_in => {
                    prefix_steps.push(CoreAdjStep::MutToSharedRef {
                        target_origin: t_orig,
                    });
                    return Ok(prefix_steps);
                }
                (
                    TypeKind::Ref {
                        mutable: have_mut,
                        inner: s_in,
                        ..
                    },
                    TypeKind::RawPtr {
                        mutable: want_mut,
                        inner: d_in,
                    },
                ) if s_in == d_in && (!want_mut || have_mut) => {
                    self.provenance_pinned_coercions += 1;
                    prefix_steps.push(CoreAdjStep::RefToRawPtr { mutable: want_mut });
                    return Ok(prefix_steps);
                }
                (
                    TypeKind::FnItem {
                        sig_id: s_sig,
                        captures_len: 0,
                    },
                    TypeKind::FnPtr { sig_id: d_sig },
                ) if s_sig == d_sig => {
                    prefix_steps.push(CoreAdjStep::ReifyFnPtr);
                    return Ok(prefix_steps);
                }
                (
                    _,
                    TypeKind::Ref {
                        origin,
                        mutable,
                        inner,
                    },
                ) if cur_ty == inner => {
                    let step = if mutable {
                        CoreAdjStep::BorrowMut {
                            origin,
                            two_phase: true,
                        }
                    } else {
                        CoreAdjStep::BorrowShared { origin }
                    };
                    prefix_steps.push(step);
                    return Ok(prefix_steps);
                }
                (_, TypeKind::DynTrait { trait_id }) => {
                    if let Ok(vtable_witness) = self.prove_trait(cur_ty, TRAIT_UNSIZE, 16) {
                        prefix_steps.push(CoreAdjStep::UnsizeVtable {
                            vtable_witness,
                            trait_id,
                        });
                        return Ok(prefix_steps);
                    }
                }
                _ => {}
            }

            // Advance one deref hop (built-in reference/pointer deref first, then overloaded Deref)
            match cur_kind {
                TypeKind::Ref { inner, .. } | TypeKind::RawPtr { inner, .. } => {
                    prefix_steps.push(CoreAdjStep::BuiltinDeref);
                    cur_ty = inner;
                }
                _ => {
                    if let Ok(wid) = self.prove_trait(cur_ty, TRAIT_DEREF, 16) {
                        let Some(target_ty) = self.witnesses[wid.0 as usize].assoc_ty else {
                            break;
                        };
                        prefix_steps.push(CoreAdjStep::OverloadedDeref {
                            impl_witness: wid,
                            is_mut: false,
                            target_ty,
                        });
                        cur_ty = target_ty;
                    } else {
                        break;
                    }
                }
            }
        }

        Err(ElaborateError::TypeMismatch {
            expected: dst_ty,
            found: src_ty,
        })
    }

    /// Elaborates a Rust function from source, tracks linear (`!Leak`) parameter consumption across
    /// control-flow branches, emits a `PceUnit`, and verifies it via `werx-pce-kernel`.
    pub fn elaborate_and_verify_fn(
        mut self,
        src: &str,
        linear_param_names: &[&str],
    ) -> Result<PceUnit, ElaborateError> {
        let mut syms = SymbolInterner::new();
        let tokens = lex_source(src, &mut syms);
        let mut parser = SoaParser::new(&tokens);
        let fn_node = parser
            .parse_fn_def()
            .map_err(|_| ElaborateError::ParseFailed)?;

        let store = &parser.store;
        let f_idx = fn_node.0 as usize;
        let params_len = usize::from(store.flags[f_idx]);
        let params_start = store.rhs[f_idx] as usize;
        let body_id = NodeId(store.extra[f_idx]);

        let mut env: BTreeMap<SymbolId, LocalBinding> = BTreeMap::new();
        let mut linear_slots_mask = 0u64;
        let mut next_linear_bit = 0u8;

        for i in 0..params_len {
            let sym = store.params_pool[params_start + i];
            let name = syms.resolve(sym).unwrap_or("");
            let linear_bit = if linear_param_names.contains(&name) && next_linear_bit < 64 {
                let b = next_linear_bit;
                linear_slots_mask |= 1u64 << b;
                next_linear_bit += 1;
                Some(b)
            } else {
                None
            };
            env.insert(
                sym,
                LocalBinding {
                    ty: self.ty_u64,
                    linear_bit,
                },
            );
        }

        let mut consumed_mask = 0u64;
        let ret_ty = self.elaborate_block(
            store,
            body_id,
            &mut env,
            linear_slots_mask,
            &mut consumed_mask,
        )?;

        let unconsumed = linear_slots_mask & !consumed_mask;
        if unconsumed != 0 {
            return Err(ElaborateError::UnconsumedLinearBinding {
                remaining_mask: unconsumed,
            });
        }

        let unit = PceUnit {
            types: self.types,
            impl_headers: self.impl_headers,
            impl_predicates: self.impl_predicates,
            witnesses: self.witnesses,
            witness_children: self.witness_children,
            join_masks: self.join_masks,
            node_types: self.node_types,
            adjustments: self.adjustments,
            provenance_pinned_coercions: self.provenance_pinned_coercions,
            return_ty: ret_ty,
        };
        unit.verify_with_kernel()
            .map_err(ElaborateError::KernelRejected)?;
        Ok(unit)
    }

    fn elaborate_block(
        &mut self,
        store: &FlatSyntaxStore,
        block_id: NodeId,
        env: &mut BTreeMap<SymbolId, LocalBinding>,
        linear_slots_mask: u64,
        consumed_mask: &mut u64,
    ) -> Result<TypeId, ElaborateError> {
        let b_idx = block_id.0 as usize;
        let start = store.lhs[b_idx] as usize;
        let len = store.rhs[b_idx] as usize;
        let stmts: Vec<NodeId> = store.node_lists[start..start + len].to_vec();

        let mut last_ty = self.ty_unit;
        for stmt in stmts {
            let s_idx = stmt.0 as usize;
            match store.kinds[s_idx] {
                NodeKind::LetStmt => {
                    let sym = SymbolId(store.lhs[s_idx]);
                    let init_id = NodeId(store.rhs[s_idx]);
                    let init_ty = self.elaborate_expr(store, init_id, env, consumed_mask)?;
                    env.insert(
                        sym,
                        LocalBinding {
                            ty: init_ty,
                            linear_bit: None,
                        },
                    );
                }
                NodeKind::ReturnStmt => {
                    let expr_id = NodeId(store.lhs[s_idx]);
                    let expr_ty = self.elaborate_expr(store, expr_id, env, consumed_mask)?;
                    let coerced = self.coerce_node(expr_id, expr_ty, self.ty_u64)?;
                    last_ty = coerced;
                }
                NodeKind::IfExpr => {
                    last_ty = self.elaborate_if(
                        store,
                        stmt,
                        env,
                        linear_slots_mask,
                        consumed_mask,
                    )?;
                }
                _ => {
                    last_ty = self.elaborate_expr(store, stmt, env, consumed_mask)?;
                }
            }
        }
        self.node_types.insert(block_id, last_ty);
        Ok(last_ty)
    }

    fn elaborate_if(
        &mut self,
        store: &FlatSyntaxStore,
        if_id: NodeId,
        env: &mut BTreeMap<SymbolId, LocalBinding>,
        linear_slots_mask: u64,
        consumed_mask: &mut u64,
    ) -> Result<TypeId, ElaborateError> {
        let idx = if_id.0 as usize;
        let cond_id = NodeId(store.lhs[idx]);
        let cond_ty = self.elaborate_expr(store, cond_id, env, consumed_mask)?;
        let _ = self.coerce_node(cond_id, cond_ty, self.ty_bool)?;

        let mut left_consumed = *consumed_mask;
        let mut left_env = env.clone();
        let then_ty = self.elaborate_block(
            store,
            NodeId(store.rhs[idx]),
            &mut left_env,
            linear_slots_mask,
            &mut left_consumed,
        )?;

        let mut right_consumed = *consumed_mask;
        let else_raw = store.extra[idx];
        let out_ty = if else_raw != u32::MAX {
            let mut right_env = env.clone();
            let else_ty = self.elaborate_block(
                store,
                NodeId(else_raw),
                &mut right_env,
                linear_slots_mask,
                &mut right_consumed,
            )?;
            if then_ty != else_ty {
                return Err(ElaborateError::TypeMismatch {
                    expected: then_ty,
                    found: else_ty,
                });
            }
            then_ty
        } else {
            self.ty_unit
        };

        // Emit structured Tier-A join certificate for O(N) verification in `werx-pce-kernel`!
        self.join_masks.push(RegionJoinMask {
            linear_slots_mask,
            left_consumed_mask: left_consumed,
            right_consumed_mask: right_consumed,
            active_excl_view_a: 0,
            active_excl_view_b: 0,
        });
        *consumed_mask = left_consumed | right_consumed;
        self.node_types.insert(if_id, out_ty);
        Ok(out_ty)
    }

    fn elaborate_expr(
        &mut self,
        store: &FlatSyntaxStore,
        nid: NodeId,
        env: &BTreeMap<SymbolId, LocalBinding>,
        consumed_mask: &mut u64,
    ) -> Result<TypeId, ElaborateError> {
        let idx = nid.0 as usize;
        let ty = match store.kinds[idx] {
            NodeKind::IntLit => self.ty_u64,
            NodeKind::VarRef => {
                let sym = SymbolId(store.lhs[idx]);
                let binding = env.get(&sym).ok_or(ElaborateError::UnboundVariable)?;
                if let Some(bit) = binding.linear_bit {
                    let mask = 1u64 << bit;
                    if (*consumed_mask & mask) != 0 {
                        return Err(ElaborateError::UseAfterLinearMove { slot_bit: bit });
                    }
                    *consumed_mask |= mask;
                }
                binding.ty
            }
            NodeKind::BoxAlloc => {
                let inner_id = NodeId(store.lhs[idx]);
                let inner_ty = self.elaborate_expr(store, inner_id, env, consumed_mask)?;
                self.intern_box_type(inner_ty)
            }
            NodeKind::Deref => {
                let inner_id = NodeId(store.lhs[idx]);
                let ptr_ty = self.elaborate_expr(store, inner_id, env, consumed_mask)?;
                match self.types[ptr_ty.0 as usize] {
                    TypeKind::Ref { inner, .. } | TypeKind::RawPtr { inner, .. } => {
                        self.adjustments.push(RecordedAdjustment {
                            node: nid,
                            src_ty: ptr_ty,
                            dst_ty: inner,
                            steps: vec![CoreAdjStep::BuiltinDeref],
                        });
                        inner
                    }
                    _ => {
                        let wid = self.prove_trait(ptr_ty, TRAIT_DEREF, 16)?;
                        let target_ty = self.witnesses[wid.0 as usize]
                            .assoc_ty
                            .ok_or(ElaborateError::TypeMismatch {
                                expected: self.ty_u64,
                                found: ptr_ty,
                            })?;
                        self.adjustments.push(RecordedAdjustment {
                            node: nid,
                            src_ty: ptr_ty,
                            dst_ty: target_ty,
                            steps: vec![CoreAdjStep::OverloadedDeref {
                                impl_witness: wid,
                                is_mut: false,
                                target_ty,
                            }],
                        });
                        target_ty
                    }
                }
            }
            NodeKind::Add | NodeKind::Sub => {
                let lhs_id = NodeId(store.lhs[idx]);
                let rhs_id = NodeId(store.rhs[idx]);
                let l_ty = self.elaborate_expr(store, lhs_id, env, consumed_mask)?;
                let r_ty = self.elaborate_expr(store, rhs_id, env, consumed_mask)?;
                let _ = self.coerce_node(lhs_id, l_ty, self.ty_u64)?;
                let _ = self.coerce_node(rhs_id, r_ty, self.ty_u64)?;
                self.ty_u64
            }
            NodeKind::EqEq => {
                let lhs_id = NodeId(store.lhs[idx]);
                let rhs_id = NodeId(store.rhs[idx]);
                let l_ty = self.elaborate_expr(store, lhs_id, env, consumed_mask)?;
                let r_ty = self.elaborate_expr(store, rhs_id, env, consumed_mask)?;
                if l_ty != r_ty {
                    let _ = self.coerce_node(rhs_id, r_ty, l_ty)?;
                }
                self.ty_bool
            }
            _ => return Err(ElaborateError::ParseFailed),
        };
        self.node_types.insert(nid, ty);
        Ok(ty)
    }

    fn coerce_node(
        &mut self,
        node: NodeId,
        src_ty: TypeId,
        dst_ty: TypeId,
    ) -> Result<TypeId, ElaborateError> {
        let steps = self.synthesize_coercion(src_ty, dst_ty, 8)?;
        if !steps.is_empty() {
            self.adjustments.push(RecordedAdjustment {
                node,
                src_ty,
                dst_ty,
                steps,
            });
        }
        Ok(dst_ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elaborates_overloaded_box_deref_and_symmetric_linear_branches_verified_by_kernel() {
        let src = r#"
            fn consume_linear_token(tok: u64, flag: u64) -> u64 {
                if flag == 0 {
                    let b = Box(tok + 10);
                    return *b;
                } else {
                    let c = Box(tok + 20);
                    return *c;
                }
            }
        "#;
        let unit = Elaborator::new()
            .elaborate_and_verify_fn(src, &["tok"])
            .expect("elaborates and passes O(N) PCE kernel verification");

        assert_eq!(unit.return_ty, TypeId(3)); // PRIM_U64
        assert_eq!(unit.witnesses.len(), 1); // Deduplicated `Box<u64>: Deref<Target = u64>`
        assert_eq!(unit.join_masks.len(), 1);
        assert!(unit.adjustments.len() >= 2);
    }

    #[test]
    fn kernel_traps_asymmetric_linear_branch_consumption() {
        let asymmetric_src = r#"
            fn leak_on_else(tok: u64, flag: u64) -> u64 {
                if flag == 0 {
                    return tok + 1;
                } else {
                    return 0;
                }
            }
        "#;
        let err = Elaborator::new()
            .elaborate_and_verify_fn(asymmetric_src, &["tok"])
            .expect_err("must reject linear token leaked on else branch");

        assert_eq!(
            err,
            ElaborateError::KernelRejected(KernelError::LinearConsumptionMismatch { slot_diff: 1 })
        );
    }

    #[test]
    fn synthesizes_multi_hop_autoderef_autoref_and_pins_raw_ptr_provenance() {
        let mut elab = Elaborator::new();
        let u64_ty = elab.ty_u64;
        let box_u64 = elab.intern_box_type(u64_ty);
        let box_box_u64 = elab.intern_box_type(box_u64);
        let origin_in = elab.fresh_origin();
        let origin_out = elab.fresh_origin();

        let ref_nested = elab.intern_type(TypeKind::Ref {
            origin: origin_in,
            mutable: false,
            inner: box_box_u64,
        });
        let target_ref_u64 = elab.intern_type(TypeKind::Ref {
            origin: origin_out,
            mutable: false,
            inner: u64_ty,
        });

        // `&Box<Box<u64>>` -> `&u64`: BuiltinDeref -> OverloadedDeref -> OverloadedDeref -> BorrowShared
        let steps = elab
            .synthesize_coercion(ref_nested, target_ref_u64, 8)
            .expect("synthesizes 4-step autoderef+autoref chain");
        assert_eq!(steps.len(), 4);

        // `&u64` -> `*const u64`: emits `RefToRawPtr` and pins provenance conservatively
        let raw_const_u64 = elab.intern_type(TypeKind::RawPtr {
            mutable: false,
            inner: u64_ty,
        });
        let ptr_steps = elab
            .synthesize_coercion(target_ref_u64, raw_const_u64, 4)
            .expect("coerces shared ref to *const u64");
        assert_eq!(ptr_steps, vec![CoreAdjStep::RefToRawPtr { mutable: false }]);
        assert_eq!(elab.provenance_pinned_coercions, 1);

        elab.adjustments.push(RecordedAdjustment {
            node: NodeId(0),
            src_ty: ref_nested,
            dst_ty: target_ref_u64,
            steps,
        });
        elab.adjustments.push(RecordedAdjustment {
            node: NodeId(1),
            src_ty: target_ref_u64,
            dst_ty: raw_const_u64,
            steps: ptr_steps,
        });

        let unit = PceUnit {
            types: elab.types,
            impl_headers: elab.impl_headers,
            impl_predicates: elab.impl_predicates,
            witnesses: elab.witnesses,
            witness_children: elab.witness_children,
            join_masks: Vec::new(),
            node_types: BTreeMap::new(),
            adjustments: elab.adjustments,
            provenance_pinned_coercions: elab.provenance_pinned_coercions,
            return_ty: raw_const_u64,
        };
        assert_eq!(unit.verify_with_kernel(), Ok(()));
    }
}
