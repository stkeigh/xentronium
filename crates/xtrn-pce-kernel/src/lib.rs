// SPDX-License-Identifier: MIT OR Apache-2.0

//! Trusted linear-time O(N) Proof-Carrying Elaboration (PCE) semantic verifier.

#![forbid(unsafe_code)]

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct TypeId(pub u32);
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct TraitId(pub u32);
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct WitnessId(pub u32);
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct OriginId(pub u32);
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Ord, PartialOrd)]
pub struct LoanId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum TypeKind {
    Never,
    Prim(u16),
    Adt {
        def_id: u32,
        args_start: u32,
        args_len: u16,
    },
    Ref {
        origin: OriginId,
        mutable: bool,
        inner: TypeId,
    },
    RawPtr {
        mutable: bool,
        inner: TypeId,
    },
    DynTrait {
        trait_id: TraitId,
    },
    FnItem {
        sig_id: u32,
        captures_len: u16,
    },
    FnPtr {
        sig_id: u32,
    },
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum CoreAdjStep {
    BuiltinDeref,
    OverloadedDeref {
        impl_witness: WitnessId,
        is_mut: bool,
        target_ty: TypeId,
    },
    BorrowShared {
        origin: OriginId,
    },
    BorrowMut {
        origin: OriginId,
        two_phase: bool,
    },
    MutToSharedRef {
        target_origin: OriginId,
    },
    RefToRawPtr {
        mutable: bool,
    },
    UnsizeVtable {
        vtable_witness: WitnessId,
        trait_id: TraitId,
    },
    ReifyFnPtr,
    NeverCoerce {
        target_ty: TypeId,
    },
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ImplHeader {
    pub trait_id: TraitId,
    pub self_ty: TypeId,
    pub assoc_target_ty: Option<TypeId>,
    pub required_predicates_start: u32,
    pub required_predicates_len: u16,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct TraitPredicate {
    pub self_ty: TypeId,
    pub trait_id: TraitId,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct TraitWitnessNode {
    pub impl_id: u32,
    pub proven_self_ty: TypeId,
    pub proven_trait_id: TraitId,
    pub assoc_ty: Option<TypeId>,
    pub children_start: u32,
    pub children_len: u16,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct RegionJoinMask {
    pub linear_slots_mask: u64,
    pub left_consumed_mask: u64,
    pub right_consumed_mask: u64,
    pub active_excl_view_a: u64,
    pub active_excl_view_b: u64,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct OriginSubsetEdge {
    pub sub: OriginId,
    pub sup: OriginId,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct LoanInvalidationCheck {
    pub killed_loan: LoanId,
    pub live_origin: OriginId,
}

pub enum BorrowCertificate {
    StructuredBitmask {
        joins_start: u32,
        joins_len: u32,
    },
    PreSolvedOriginDag {
        num_origins: u32,
        words_per_origin: u16,
        origin_bitsets_start: u32,
        seed_loans_start: u32,
        seed_loans_len: u32,
        subset_edges_start: u32,
        subset_edges_len: u32,
        invalidations_start: u32,
        invalidations_len: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KernelError {
    OutOfBoundsIndex,
    InvalidAdjustmentStep(CoreAdjStep),
    InvalidTraitWitness(WitnessId),
    LinearConsumptionMismatch { slot_diff: u64 },
    OverlappingExclusiveViews { conflict_mask: u64 },
    MissingSeedLoan { origin: OriginId, loan: LoanId },
    SubsetInclusionViolated { sub: OriginId, sup: OriginId },
    UseWhileLoanInvalidated { origin: OriginId, loan: LoanId },
}

pub struct PceKernelEnv<'a> {
    pub types: &'a [TypeKind],
    pub deref_trait: TraitId,
    pub deref_mut_trait: TraitId,
    pub unsize_trait: TraitId,
    pub impl_headers: &'a [ImplHeader],
    pub impl_predicates: &'a [TraitPredicate],
    pub witnesses: &'a [TraitWitnessNode],
    pub witness_children: &'a [WitnessId],
    pub join_masks: &'a [RegionJoinMask],
    pub bitset_words: &'a [u64],
    pub seed_loans: &'a [(OriginId, LoanId)],
    pub subset_edges: &'a [OriginSubsetEdge],
    pub invalidations: &'a [LoanInvalidationCheck],
}

impl<'a> PceKernelEnv<'a> {
    fn ty(&self, id: TypeId) -> Result<TypeKind, KernelError> {
        self.types
            .get(id.0 as usize)
            .copied()
            .ok_or(KernelError::OutOfBoundsIndex)
    }

    pub fn verify_all_witnesses(&self) -> Result<(), KernelError> {
        for (idx, node) in self.witnesses.iter().enumerate() {
            let wid = WitnessId(idx as u32);
            let header = self
                .impl_headers
                .get(node.impl_id as usize)
                .ok_or(KernelError::OutOfBoundsIndex)?;

            if header.trait_id != node.proven_trait_id
                || header.self_ty != node.proven_self_ty
                || header.assoc_target_ty != node.assoc_ty
                || header.required_predicates_len != node.children_len
            {
                return Err(KernelError::InvalidTraitWitness(wid));
            }

            let c_start = node.children_start as usize;
            let p_start = header.required_predicates_start as usize;
            let len = node.children_len as usize;

            let child_ids = self
                .witness_children
                .get(c_start..c_start + len)
                .ok_or(KernelError::OutOfBoundsIndex)?;
            let req_preds = self
                .impl_predicates
                .get(p_start..p_start + len)
                .ok_or(KernelError::OutOfBoundsIndex)?;

            for (&child_wid, req) in child_ids.iter().zip(req_preds.iter()) {
                if (child_wid.0 as usize) >= idx {
                    return Err(KernelError::InvalidTraitWitness(wid));
                }
                let child = &self.witnesses[child_wid.0 as usize];
                if child.proven_self_ty != req.self_ty || child.proven_trait_id != req.trait_id {
                    return Err(KernelError::InvalidTraitWitness(wid));
                }
            }
        }
        Ok(())
    }

    pub fn verify_adj_chain(
        &self,
        mut cur_ty: TypeId,
        steps: &[CoreAdjStep],
        intern_ref: impl Fn(OriginId, bool, TypeId) -> Result<TypeId, KernelError>,
        intern_ptr: impl Fn(bool, TypeId) -> Result<TypeId, KernelError>,
        intern_dyn: impl Fn(TraitId) -> Result<TypeId, KernelError>,
        intern_fn_ptr: impl Fn(u32) -> Result<TypeId, KernelError>,
    ) -> Result<TypeId, KernelError> {
        for &step in steps {
            cur_ty = match (step, self.ty(cur_ty)?) {
                (CoreAdjStep::BuiltinDeref, TypeKind::Ref { inner, .. })
                | (CoreAdjStep::BuiltinDeref, TypeKind::RawPtr { inner, .. }) => inner,

                (
                    CoreAdjStep::OverloadedDeref {
                        impl_witness,
                        is_mut,
                        target_ty,
                    },
                    _,
                ) => {
                    let w = self
                        .witnesses
                        .get(impl_witness.0 as usize)
                        .ok_or(KernelError::OutOfBoundsIndex)?;
                    let expected = if is_mut {
                        self.deref_mut_trait
                    } else {
                        self.deref_trait
                    };
                    if w.proven_self_ty != cur_ty
                        || w.proven_trait_id != expected
                        || w.assoc_ty != Some(target_ty)
                    {
                        return Err(KernelError::InvalidAdjustmentStep(step));
                    }
                    target_ty
                }

                (CoreAdjStep::BorrowShared { origin }, _) => intern_ref(origin, false, cur_ty)?,
                (CoreAdjStep::BorrowMut { origin, .. }, _) => intern_ref(origin, true, cur_ty)?,

                (
                    CoreAdjStep::MutToSharedRef { target_origin },
                    TypeKind::Ref {
                        mutable: true,
                        inner,
                        ..
                    },
                ) => intern_ref(target_origin, false, inner)?,

                (
                    CoreAdjStep::RefToRawPtr { mutable: want_mut },
                    TypeKind::Ref {
                        mutable: have_mut,
                        inner,
                        ..
                    },
                ) if !want_mut || have_mut => intern_ptr(want_mut, inner)?,

                (
                    CoreAdjStep::UnsizeVtable {
                        vtable_witness,
                        trait_id,
                    },
                    _,
                ) => {
                    let w = self
                        .witnesses
                        .get(vtable_witness.0 as usize)
                        .ok_or(KernelError::OutOfBoundsIndex)?;
                    if w.proven_self_ty != cur_ty || w.proven_trait_id != self.unsize_trait {
                        return Err(KernelError::InvalidAdjustmentStep(step));
                    }
                    intern_dyn(trait_id)?
                }

                (
                    CoreAdjStep::ReifyFnPtr,
                    TypeKind::FnItem {
                        sig_id,
                        captures_len: 0,
                    },
                ) => intern_fn_ptr(sig_id)?,

                (CoreAdjStep::NeverCoerce { target_ty }, TypeKind::Never) => target_ty,

                _ => return Err(KernelError::InvalidAdjustmentStep(step)),
            };
        }
        Ok(cur_ty)
    }

    pub fn verify_borrow_cert(&self, cert: &BorrowCertificate) -> Result<(), KernelError> {
        match *cert {
            BorrowCertificate::StructuredBitmask {
                joins_start,
                joins_len,
            } => {
                let start = joins_start as usize;
                let joins = self
                    .join_masks
                    .get(start..start + joins_len as usize)
                    .ok_or(KernelError::OutOfBoundsIndex)?;

                for j in joins {
                    let diff = (j.left_consumed_mask ^ j.right_consumed_mask) & j.linear_slots_mask;
                    if diff != 0 {
                        return Err(KernelError::LinearConsumptionMismatch { slot_diff: diff });
                    }
                    let overlap = j.active_excl_view_a & j.active_excl_view_b;
                    if overlap != 0 {
                        return Err(KernelError::OverlappingExclusiveViews {
                            conflict_mask: overlap,
                        });
                    }
                }
                Ok(())
            }
            BorrowCertificate::PreSolvedOriginDag {
                num_origins,
                words_per_origin,
                origin_bitsets_start,
                seed_loans_start,
                seed_loans_len,
                subset_edges_start,
                subset_edges_len,
                invalidations_start,
                invalidations_len,
            } => {
                let w = words_per_origin as usize;
                let total_words = (num_origins as usize)
                    .checked_mul(w)
                    .ok_or(KernelError::OutOfBoundsIndex)?;
                let b_start = origin_bitsets_start as usize;
                let table = self
                    .bitset_words
                    .get(b_start..b_start + total_words)
                    .ok_or(KernelError::OutOfBoundsIndex)?;

                let origin_slice = |o: OriginId| -> Result<&[u64], KernelError> {
                    if o.0 >= num_origins {
                        return Err(KernelError::OutOfBoundsIndex);
                    }
                    let idx = (o.0 as usize) * w;
                    Ok(&table[idx..idx + w])
                };

                let s_start = seed_loans_start as usize;
                let s_end = (seed_loans_start + seed_loans_len) as usize;
                let seeds = self
                    .seed_loans
                    .get(s_start..s_end)
                    .ok_or(KernelError::OutOfBoundsIndex)?;
                for &(origin, loan) in seeds {
                    let words = origin_slice(origin)?;
                    let word_idx = (loan.0 as usize) / 64;
                    let bit_idx = (loan.0 as usize) % 64;
                    let word = *words.get(word_idx).ok_or(KernelError::OutOfBoundsIndex)?;
                    if (word & (1u64 << bit_idx)) == 0 {
                        return Err(KernelError::MissingSeedLoan { origin, loan });
                    }
                }

                let e_start = subset_edges_start as usize;
                let e_end = (subset_edges_start + subset_edges_len) as usize;
                let edges = self
                    .subset_edges
                    .get(e_start..e_end)
                    .ok_or(KernelError::OutOfBoundsIndex)?;
                for edge in edges {
                    let sub_w = origin_slice(edge.sub)?;
                    let sup_w = origin_slice(edge.sup)?;
                    for (&a, &b) in sub_w.iter().zip(sup_w.iter()) {
                        if (a & !b) != 0 {
                            return Err(KernelError::SubsetInclusionViolated {
                                sub: edge.sub,
                                sup: edge.sup,
                            });
                        }
                    }
                }

                let k_start = invalidations_start as usize;
                let k_end = (invalidations_start + invalidations_len) as usize;
                let kills = self
                    .invalidations
                    .get(k_start..k_end)
                    .ok_or(KernelError::OutOfBoundsIndex)?;
                for k in kills {
                    let live_w = origin_slice(k.live_origin)?;
                    let word_idx = (k.killed_loan.0 as usize) / 64;
                    let bit_idx = (k.killed_loan.0 as usize) % 64;
                    let word = *live_w.get(word_idx).ok_or(KernelError::OutOfBoundsIndex)?;
                    if (word & (1u64 << bit_idx)) != 0 {
                        return Err(KernelError::UseWhileLoanInvalidated {
                            origin: k.live_origin,
                            loan: k.killed_loan,
                        });
                    }
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_env<'a>() -> PceKernelEnv<'a> {
        PceKernelEnv {
            types: &[],
            deref_trait: TraitId(1),
            deref_mut_trait: TraitId(2),
            unsize_trait: TraitId(3),
            impl_headers: &[],
            impl_predicates: &[],
            witnesses: &[],
            witness_children: &[],
            join_masks: &[],
            bitset_words: &[],
            seed_loans: &[],
            subset_edges: &[],
            invalidations: &[],
        }
    }

    #[test]
    fn rejects_cyclic_trait_witness_dag() {
        let headers = [ImplHeader {
            trait_id: TraitId(10),
            self_ty: TypeId(0),
            assoc_target_ty: None,
            required_predicates_start: 0,
            required_predicates_len: 1,
        }];
        let preds = [TraitPredicate {
            self_ty: TypeId(0),
            trait_id: TraitId(10),
        }];
        let witnesses = [TraitWitnessNode {
            impl_id: 0,
            proven_self_ty: TypeId(0),
            proven_trait_id: TraitId(10),
            assoc_ty: None,
            children_start: 0,
            children_len: 1,
        }];
        let children = [WitnessId(0)];

        let mut env = empty_env();
        env.impl_headers = &headers;
        env.impl_predicates = &preds;
        env.witnesses = &witnesses;
        env.witness_children = &children;

        assert_eq!(
            env.verify_all_witnesses(),
            Err(KernelError::InvalidTraitWitness(WitnessId(0)))
        );
    }

    #[test]
    fn rejects_asymmetric_linear_branch_consumption_and_overlapping_views() {
        let bad_linear = [RegionJoinMask {
            linear_slots_mask: 0b0101,
            left_consumed_mask: 0b0101,
            right_consumed_mask: 0b0001,
            active_excl_view_a: 0b0010,
            active_excl_view_b: 0b1000,
        }];
        let mut env = empty_env();
        env.join_masks = &bad_linear;
        let cert = BorrowCertificate::StructuredBitmask {
            joins_start: 0,
            joins_len: 1,
        };
        assert_eq!(
            env.verify_borrow_cert(&cert),
            Err(KernelError::LinearConsumptionMismatch { slot_diff: 0b0100 })
        );

        let bad_view = [RegionJoinMask {
            linear_slots_mask: 0b0001,
            left_consumed_mask: 0b0001,
            right_consumed_mask: 0b0001,
            active_excl_view_a: 0b0110,
            active_excl_view_b: 0b0010,
        }];
        env.join_masks = &bad_view;
        assert_eq!(
            env.verify_borrow_cert(&cert),
            Err(KernelError::OverlappingExclusiveViews {
                conflict_mask: 0b0010
            })
        );
    }

    #[test]
    fn stress_polonius_multi_word_origin_dag_catches_poisoned_loan_bit() {
        let mut words = vec![0u64; 40];
        let word_idx = 477 / 64;
        let bit_mask = 1u64 << (477 % 64);
        words[word_idx] |= bit_mask;
        words[10 + word_idx] |= bit_mask;
        words[20 + word_idx] |= bit_mask;

        let seeds = [(OriginId(0), LoanId(477))];
        let edges = [
            OriginSubsetEdge {
                sub: OriginId(0),
                sup: OriginId(1),
            },
            OriginSubsetEdge {
                sub: OriginId(1),
                sup: OriginId(2),
            },
        ];
        let kills = [LoanInvalidationCheck {
            killed_loan: LoanId(477),
            live_origin: OriginId(3),
        }];

        let cert = BorrowCertificate::PreSolvedOriginDag {
            num_origins: 4,
            words_per_origin: 10,
            origin_bitsets_start: 0,
            seed_loans_start: 0,
            seed_loans_len: 1,
            subset_edges_start: 0,
            subset_edges_len: 2,
            invalidations_start: 0,
            invalidations_len: 1,
        };

        let mut env = empty_env();
        env.bitset_words = &words;
        env.seed_loans = &seeds;
        env.subset_edges = &edges;
        env.invalidations = &kills;
        assert_eq!(env.verify_borrow_cert(&cert), Ok(()));

        let mut words_invalidated = words.clone();
        words_invalidated[30 + word_idx] |= bit_mask;
        env.bitset_words = &words_invalidated;
        assert_eq!(
            env.verify_borrow_cert(&cert),
            Err(KernelError::UseWhileLoanInvalidated {
                origin: OriginId(3),
                loan: LoanId(477),
            })
        );
    }
}
