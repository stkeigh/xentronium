// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decidable Difference-Bound Matrix (DBM) range and branded slice-index verifier.

#![forbid(unsafe_code)]

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SymVar(pub u16);

/// Reserved anchor `SymVar(0)` represents constant `0`.
pub const ZERO_VAR: SymVar = SymVar(0);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum IndexLowering {
    /// Statically proven `0 <= idx` and `idx <= len - 1`; lowers without panic landing pads.
    ProvenUnchecked { max_diff_from_len: i64 },
    /// Could not discharge statically; retains explicit bounds-check trap.
    RuntimeBoundsCheckRequired,
}

/// Difference-Bound Matrix tracking `v_i - v_j <= weight` over local SSA index expressions.
#[derive(Clone, Debug)]
pub struct DifferenceBoundDomain {
    n: usize,
    dist: Vec<Option<i64>>,
}

impl DifferenceBoundDomain {
    pub fn new(num_vars: usize) -> Self {
        let mut dist = vec![None; num_vars * num_vars];
        for i in 0..num_vars {
            dist[i * num_vars + i] = Some(0);
        }
        Self { n: num_vars, dist }
    }

    fn idx(&self, u: SymVar, v: SymVar) -> usize {
        (u.0 as usize) * self.n + (v.0 as usize)
    }

    /// Asserts `u - v <= c`. Returns `false` if a negative self-cycle (dead branch) is derived.
    pub fn assert_leq_diff(&mut self, u: SymVar, v: SymVar, c: i64) -> bool {
        if (u.0 as usize) >= self.n || (v.0 as usize) >= self.n {
            return false;
        }
        let uv = self.idx(u, v);
        if let Some(existing) = self.dist[uv]
            && existing <= c
        {
            return true;
        }
        self.dist[uv] = Some(c);

        for i in 0..self.n {
            let Some(d_iu) = self.dist[i * self.n + (u.0 as usize)] else { continue };
            for j in 0..self.n {
                let Some(d_vj) = self.dist[(v.0 as usize) * self.n + j] else { continue };
                let Some(cand) = d_iu.checked_add(c).and_then(|x| x.checked_add(d_vj)) else {
                    continue;
                };
                let ij = i * self.n + j;
                let should_update = match self.dist[ij] {
                    None => true,
                    Some(cur) => cand < cur,
                };
                if should_update {
                    self.dist[ij] = Some(cand);
                }
            }
        }

        for k in 0..self.n {
            if let Some(diag) = self.dist[k * self.n + k]
                && diag < 0
            {
                return false;
            }
        }
        true
    }

    pub fn assert_non_negative(&mut self, var: SymVar) -> bool {
        self.assert_leq_diff(ZERO_VAR, var, 0)
    }

    pub fn assert_half_open_range(&mut self, idx: SymVar, lo_const: u32, hi_var: SymVar) -> bool {
        self.assert_leq_diff(ZERO_VAR, idx, -i64::from(lo_const))
            && self.assert_leq_diff(idx, hi_var, -1)
    }

    pub fn classify_slice_index(&self, idx: SymVar, slice_len: SymVar) -> IndexLowering {
        if (idx.0 as usize) >= self.n || (slice_len.0 as usize) >= self.n {
            return IndexLowering::RuntimeBoundsCheckRequired;
        }
        let non_neg = matches!(self.dist[self.idx(ZERO_VAR, idx)], Some(c) if c <= 0);
        let upper = self.dist[self.idx(idx, slice_len)];
        match (non_neg, upper) {
            (true, Some(diff)) if diff <= -1 => {
                IndexLowering::ProvenUnchecked { max_diff_from_len: diff }
            }
            _ => IndexLowering::RuntimeBoundsCheckRequired,
        }
    }
}

/// Compile-time invariant brand token registry for existential zero-panic scatter indexing.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct SliceBrandId(pub u32);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct BrandedIndexToken {
    pub brand: SliceBrandId,
    pub index_var: SymVar,
}

pub fn verify_branded_slice_access(
    expected_slice_brand: SliceBrandId,
    token: BrandedIndexToken,
) -> IndexLowering {
    if expected_slice_brand == token.brand {
        IndexLowering::ProvenUnchecked { max_diff_from_len: -1 }
    } else {
        IndexLowering::RuntimeBoundsCheckRequired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proves_sliding_window_offset_unchecked() {
        // Variables: 0 = ZERO, 1 = window, 2 = buf_len, 3 = i, 4 = idx_plus_3
        let mut dbm = DifferenceBoundDomain::new(5);
        let (window, buf_len, i, idx_plus_3) = (SymVar(1), SymVar(2), SymVar(3), SymVar(4));

        // `if window + 4 <= buf.len()` -> `window - buf_len <= -4`
        assert!(dbm.assert_leq_diff(window, buf_len, -4));
        // `for i in 0..window` -> `0 <= i` and `i - window <= -1`
        assert!(dbm.assert_half_open_range(i, 0, window));
        // `let idx = i + 3` (checked no-wrap) -> `idx - i <= 3` and `i - idx <= -3`
        assert!(dbm.assert_leq_diff(idx_plus_3, i, 3));
        assert!(dbm.assert_leq_diff(i, idx_plus_3, -3));

        assert_eq!(
            dbm.classify_slice_index(idx_plus_3, buf_len),
            IndexLowering::ProvenUnchecked { max_diff_from_len: -2 }
        );
    }

    #[test]
    fn stress_survives_i64_max_overflow_without_false_proof() {
        let mut dbm = DifferenceBoundDomain::new(4);
        let (a, b, len) = (SymVar(1), SymVar(2), SymVar(3));
        assert!(dbm.assert_non_negative(a));
        assert!(dbm.assert_leq_diff(a, b, i64::MAX));
        assert!(dbm.assert_leq_diff(b, len, i64::MAX));
        // Must never wrap `i64::MAX + i64::MAX` into negative `-2`!
        assert_eq!(dbm.classify_slice_index(a, len), IndexLowering::RuntimeBoundsCheckRequired);
    }

    #[test]
    fn detects_contradictory_dead_branch_and_cross_brand_forgery() {
        let mut dbm = DifferenceBoundDomain::new(3);
        let (x, y) = (SymVar(1), SymVar(2));
        assert!(dbm.assert_leq_diff(x, y, -1)); // x < y
        assert!(!dbm.assert_leq_diff(y, x, -1)); // y < x -> contradiction!

        let tok = BrandedIndexToken { brand: SliceBrandId(7), index_var: x };
        assert_eq!(
            verify_branded_slice_access(SliceBrandId(7), tok),
            IndexLowering::ProvenUnchecked { max_diff_from_len: -1 }
        );
        assert_eq!(
            verify_branded_slice_access(SliceBrandId(8), tok),
            IndexLowering::RuntimeBoundsCheckRequired
        );
    }
}
