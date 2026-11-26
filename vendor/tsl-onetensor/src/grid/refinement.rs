//! Refinement module for updating tree statistics after splits
//!
//! This module contains the refinement strategies that update precomputed statistics
//! after each split/resplit/merge operation. The actual tree updates are handled by
//! the reducer in `grid/reducer.rs`.

use std::iter::once;

use crate::grid::state::{AffectedRange, FittingState};

pub enum RefinementStrategy {
    L2Refinement {
        alpha: f64,
        /// Prior sample size for parent anchoring (tau_0).
        /// Interpreted as "how many samples worth of confidence in the parent".
        prior_sample_size: f64,
        update_clamp: f64,
    },
    HuberRefinement {
        alpha: f64,
        c: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
    L2RefinementHonest {
        alpha: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
    HuberRefinementHonest {
        alpha: f64,
        c: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
}

#[inline]
pub fn prefix_range(prefix: &[f64], start: usize, end: usize) -> f64 {
    if start == 0 {
        prefix[end - 1]
    } else {
        prefix[end - 1] - prefix[start - 1]
    }
}

#[inline]
fn boundary_index_range(boundaries: &[usize], lo_pos: usize, hi_pos: usize) -> (usize, usize) {
    assert!(
        !boundaries.is_empty(),
        "boundary_index_range: called with empty boundaries"
    );
    if lo_pos > hi_pos {
        panic!(
            "boundary_index_range: lower position ({}) is greater than higher position ({})!",
            lo_pos, hi_pos
        );
    }
    // conservative range covering boundaries whose (start..end) intersects [lo_pos..hi_pos]
    let lo = boundaries
        .partition_point(|&b| b < lo_pos)
        .saturating_sub(1);
    let hi = boundaries
        .partition_point(|&b| b <= hi_pos)
        .min(boundaries.len() - 1);

    (lo, hi)
}

#[inline]
pub fn refinement_update(alpha: f64, s_rb: f64, s_bb: f64, n: f64) -> (f64, f64) {
    (
        s_rb / (s_bb + n * alpha) + 1.0,
        s_rb.powi(2) * (s_bb + 2.0 * n * alpha) / (s_bb + n * alpha).powi(2),
    )
}

#[inline]
pub fn l2_update_unanchored(alpha: f64, s_rb: f64, s_bb: f64) -> (f64, f64, f64) {
    let numerator = s_rb;
    let denominator = s_bb + alpha;
    let u = if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    };
    (u, denominator, numerator)
}

#[inline]
pub fn l2_update(alpha: f64, tau: f64, u_p: f64, s_rb: f64, s_bb: f64) -> (f64, f64, f64) {
    let numerator = tau.mul_add(u_p, s_rb);
    let denominator = s_bb + tau + alpha;
    let u = if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    };
    (u, denominator, numerator)
}

#[inline]
pub fn l2_gain_raw(update: f64, s_rb: f64, s_bb: f64) -> f64 {
    2.0 * update * s_rb - s_bb * update * update
}

#[inline]
pub fn l2_gain_honest(denominator: f64, numerator: f64) -> f64 {
    numerator * numerator / denominator
}

#[inline]
pub fn unpenalized_merge(
    alpha: f64,
    s_rb_left: f64,
    s_bb_left: f64,
    s_rb_right: f64,
    s_bb_right: f64,
    v_left: f64,
    v_right: f64,
    n_left: f64,
    n_right: f64,
) -> (f64, f64) {
    // Solves current_err - merged_err on unpenalized scale (r^2)
    let inv_vl = 1.0 / v_left;
    let inv_vr = 1.0 / v_right;
    let inv_vl2 = inv_vl * inv_vl;
    let inv_vr2 = inv_vr * inv_vr;

    let s_rb_union = s_rb_left + s_rb_right;
    let s_bb_union = s_bb_left + s_bb_right;

    let current_error = -2.0 * s_rb_union - s_bb_union;

    #[allow(non_snake_case)]
    let D = (s_rb_left + s_bb_left) * inv_vl + (s_rb_right + s_bb_right) * inv_vr;
    #[allow(non_snake_case)]
    let B = s_bb_left * inv_vl2 + s_bb_right * inv_vr2;

    let merged_update = (D + alpha * (n_left + n_right)) / (B + alpha * (n_left + n_right));
    let merged_error = merged_update * merged_update * B - 2.0 * merged_update * D;

    let err_reduction_merge = current_error - merged_error;
    (merged_update, err_reduction_merge)
}

#[inline]
pub fn penalized_merge(
    alpha: f64,
    s_rb_left: f64,
    s_bb_left: f64,
    s_rb_right: f64,
    s_bb_right: f64,
    v_left: f64,
    v_right: f64,
    n_left: f64,
    n_right: f64,
) -> (f64, f64) {
    let inv_vl = 1.0 / v_left;
    let inv_vr = 1.0 / v_right;
    let inv_vl2 = inv_vl * inv_vl;
    let inv_vr2 = inv_vr * inv_vr;

    let b_l = s_bb_left * inv_vl2;
    let b_r = s_bb_right * inv_vr2;
    let d_l = (s_rb_left + s_bb_left) * inv_vl;
    let d_r = (s_rb_right + s_bb_right) * inv_vr;

    let n_alpha_l = alpha * n_left;
    let n_alpha_r = alpha * n_right;

    let b_u = b_l + b_r;
    let d_u = d_l + d_r;
    let n_alpha_u = n_alpha_l + n_alpha_r;

    let denom_u = b_u + n_alpha_u;
    let merged_update = (d_u + n_alpha_u) / denom_u;

    let denom_l = b_l + n_alpha_l;
    let denom_r = b_r + n_alpha_r;

    let j_l_min = n_alpha_l - (d_l + n_alpha_l) * (d_l + n_alpha_l) / denom_l;

    let j_r_min = n_alpha_r - (d_r + n_alpha_r) * (d_r + n_alpha_r) / denom_r;

    let j_u_min = n_alpha_u - (d_u + n_alpha_u) * (d_u + n_alpha_u) / denom_u;

    let err_reduction_merge_penalized = j_l_min + j_r_min - j_u_min;
    (merged_update, err_reduction_merge_penalized)
}

#[inline]
pub fn l2_weighting(_: f64) -> f64 {
    1.0
}

#[inline]
pub fn huber_weighting(res: f64, c: f64) -> f64 {
    if res.abs() <= c {
        1.0
    } else {
        c / res.abs()
    }
}

/// Clamps a multiplier value to the exponential range [exp(-c), exp(c)] while preserving sign.
/// For finite c > 0, clamps the magnitude in log-space and preserves the sign.
/// For infinite c, returns the original value (no clamping).
#[inline]
fn clamp_multiplier_signed(m_raw: f64, c: f64) -> f64 {
    if !c.is_finite() {
        return m_raw;
    }
    if m_raw == 0.0 {
        return (-c).exp();
    }
    let s = m_raw.signum();
    let mag = (m_raw.abs()).ln().clamp(-c, c).exp();
    s * mag
}

impl RefinementStrategy {
    pub fn initialize<'a>(&'a self, mut state: FittingState<'a>) -> FittingState<'a> {
        for col in 0..state.p {
            let mut indices = (0..state.n).collect::<Vec<_>>();
            indices.sort_by(|&a, &b| state.x[[a, col]].partial_cmp(&state.x[[b, col]]).unwrap());

            for (pos, &i) in indices.iter().enumerate() {
                state.precomputed_statistics.sort_order[col][i] = pos;
            }

            // Compute per-point rb and bb values, and build prefix sums
            // At initialization, y_hat = 1 for all points, so:
            //   rb[i] = r * y * w = r * 1 * w = r * w
            //   bb[i] = y² * w = 1 * w = w
            // We only need to populate rb/bb once (col == 0), since they're point-specific
            let mut srb_acc = 0.0;
            let mut sbb_acc = 0.0;
            let mut srb = Vec::with_capacity(indices.len());
            let mut sbb = Vec::with_capacity(indices.len());

            for &i in indices.iter() {
                let r = state.residuals[i];
                let y = state.y_hat[i];
                let w = self.weight(r);
                let rb_val = r * y * w;
                let bb_val = y * y * w;

                // Store per-point values (only on first column to avoid redundant writes)
                if col == 0 {
                    state.precomputed_statistics.rb[i] = rb_val;
                    state.precomputed_statistics.bb[i] = bb_val;
                }

                srb_acc += rb_val;
                sbb_acc += bb_val;
                srb.push(srb_acc);
                sbb.push(sbb_acc);
            }

            // Store prefix sums and sorted indices BEFORE computing error reductions
            state.precomputed_statistics.prefix_sums_srb[col] = srb;
            state.precomputed_statistics.prefix_sums_sbb[col] = sbb;
            state.precomputed_statistics.sorted_indices[col] = indices;

            // Initialize interval stats: one interval covering all points
            // srb_acc and sbb_acc are the totals for the entire column
            state.precomputed_statistics.interval_stats[col] =
                vec![crate::grid::state::IntervalStats {
                    sum_rb: srb_acc,
                    sum_bb: sbb_acc,
                    n: state.n,
                }];

            // Mark duplicate values as NaN in error_reductions
            state.precomputed_statistics.sorted_indices[col]
                .iter()
                .enumerate()
                .scan(None, |last_value: &mut Option<f64>, (i, &idx)| {
                    let current_value = state.x[[idx, col]];
                    let is_duplicate = last_value
                        .map(|val| (current_value - val).abs() < f64::EPSILON)
                        .unwrap_or(false);
                    *last_value = Some(current_value);
                    Some((i, is_duplicate))
                })
                .filter(|&(_i, is_duplicate)| is_duplicate)
                .for_each(|(i, _)| {
                    state.precomputed_statistics.error_reductions_split[col][i] = f64::NAN;
                    state.precomputed_statistics.update_pairs[col][i] = (f64::NAN, f64::NAN);
                    state.precomputed_statistics.error_reductions_split_pairs[col][i] =
                        (f64::NAN, f64::NAN);
                });
        }

        // Compute error reductions AFTER all columns have been initialized
        state = self.update_error_reductions_split_for_all_cols(state);

        state.precomputed_statistics.initialized = true;
        state
    }

    pub fn update_statistics<'a>(
        &self,
        mut state: FittingState<'a>,
        col: usize,
        start: usize,
        end: usize,
        affected_points_range: &[(usize, usize)],
    ) -> FittingState<'a> {
        let updated_points = &state.precomputed_statistics.sorted_indices[col][start..end];
        if updated_points.is_empty() {
            return state;
        }

        // 1) Compute new per-point weighted contributions and store them
        // Use stored rb/bb values for old contributions (avoids prefix difference computation)
        let mut rb_new: Vec<f64> = Vec::with_capacity(updated_points.len());
        let mut bb_new: Vec<f64> = Vec::with_capacity(updated_points.len());
        for &i in updated_points.iter() {
            let r = state.residuals[i];
            let y = state.y_hat[i];
            let w = self.weight(r);
            rb_new.push(r * y * w);
            bb_new.push((y * y) * w);
        }

        // 2) For other columns, apply delta updates using stored rb/bb values
        for (c, &(min_pos, max_pos)) in affected_points_range
            .iter()
            .enumerate()
            .filter(|&(c, _)| c != col)
        {
            let span = max_pos - min_pos + 1;
            let mut bucket_dr = vec![0.0f64; span];
            let mut bucket_db = vec![0.0f64; span];

            let sort_order = &state.precomputed_statistics.sort_order[c];
            let prefix_sums_srb = &mut state.precomputed_statistics.prefix_sums_srb[c];
            let prefix_sums_sbb = &mut state.precomputed_statistics.prefix_sums_sbb[c];

            for (j, &pt) in updated_points.iter().enumerate() {
                let pos_full = sort_order[pt];
                let off = pos_full - min_pos;

                // Use stored per-point values (no prefix difference needed)
                let old_rb = state.precomputed_statistics.rb[pt];
                let old_bb = state.precomputed_statistics.bb[pt];

                bucket_dr[off] += rb_new[j] - old_rb;
                bucket_db[off] += bb_new[j] - old_bb;
            }

            let mut acc_dr = 0.0;
            let mut acc_db = 0.0;
            for off in 0..span {
                acc_dr += bucket_dr[off];
                acc_db += bucket_db[off];
                let i = min_pos + off;
                prefix_sums_srb[i] += acc_dr;
                prefix_sums_sbb[i] += acc_db;
            }

            if max_pos + 1 < prefix_sums_srb.len() {
                for v in &mut prefix_sums_srb[max_pos + 1..] {
                    *v += acc_dr;
                }
                for v in &mut prefix_sums_sbb[max_pos + 1..] {
                    *v += acc_db;
                }
            }
        }

        let prefix_sums_srb = &mut state.precomputed_statistics.prefix_sums_srb[col];
        let prefix_sums_sbb = &mut state.precomputed_statistics.prefix_sums_sbb[col];

        // 3) For the split column, rebuild the interval [start..end) and shift the tail
        let min_pos = start;
        let max_pos = end - 1;
        let prev_srb = if min_pos > 0 {
            prefix_sums_srb[min_pos - 1]
        } else {
            0.0
        };
        let prev_sbb = if min_pos > 0 {
            prefix_sums_sbb[min_pos - 1]
        } else {
            0.0
        };
        let old_last_srb = prefix_sums_srb[max_pos];
        let old_last_sbb = prefix_sums_sbb[max_pos];

        let mut acc_rb = prev_srb;
        for (k, v) in rb_new.iter().enumerate() {
            acc_rb += *v;
            prefix_sums_srb[min_pos + k] = acc_rb;
        }
        let mut acc_bb = prev_sbb;
        for (k, v) in bb_new.iter().enumerate() {
            acc_bb += *v;
            prefix_sums_sbb[min_pos + k] = acc_bb;
        }

        let diff_rb = prefix_sums_srb[max_pos] - old_last_srb;
        let diff_bb = prefix_sums_sbb[max_pos] - old_last_sbb;
        if max_pos + 1 < prefix_sums_srb.len() {
            for v in &mut prefix_sums_srb[max_pos + 1..] {
                *v += diff_rb;
            }
            for v in &mut prefix_sums_sbb[max_pos + 1..] {
                *v += diff_bb;
            }
        }

        // 4) Update stored per-point rb/bb values
        for (j, &pt) in updated_points.iter().enumerate() {
            state.precomputed_statistics.rb[pt] = rb_new[j];
            state.precomputed_statistics.bb[pt] = bb_new[j];
        }

        state
    }

    pub fn refresh_error_reduction_caches_for_affected<'a>(
        &self,
        mut state: FittingState<'a>,
        affected_ranges: &[AffectedRange],
    ) -> FittingState<'a> {
        for affected_range in affected_ranges {
            let c = affected_range.col;
            let (lo, hi) = affected_range.point_range;

            // Update split error reductions using point range
            self.update_error_reductions_split_for_col_range(&mut state, c, lo, hi);

            // Update interval stats and boundary caches using boundary interval range
            // Note: interval_range in AffectedRange is for allowed_intervals (used by constraints),
            // but we need boundary indices for cache refreshing, so compute from point range
            let n_splits = state.boundaries[c].len();
            if n_splits > 0 {
                // Compute boundary interval indices from point range
                let (blo, bhi) = state.compute_boundary_index_range(c, lo, hi);

                // Update interval stats for affected intervals (O(1) lookup for resplit/merge)
                Self::update_interval_stats_for_col_range(&mut state, c, blo, bhi);

                // Convert interval range to boundary range
                // Intervals [blo, bhi] affect boundaries [blo-1, bhi] (clamped to valid boundaries)
                let n_boundaries = state.boundaries[c].len();
                if n_boundaries > 0 {
                    let boundary_lo = blo.saturating_sub(1);
                    let boundary_hi = bhi.min(n_boundaries - 1);

                    self.update_error_reductions_resplit_for_col_range(
                        &mut state,
                        c,
                        boundary_lo,
                        boundary_hi,
                    );
                    self.update_error_reductions_merge_for_col_range(
                        &mut state,
                        c,
                        boundary_lo,
                        boundary_hi,
                    );
                }
            }
        }

        state
    }

    /// Recompute interval stats for affected intervals using prefix sums
    fn update_interval_stats_for_col_range(
        state: &mut FittingState,
        col: usize,
        blo: usize,
        bhi: usize,
    ) {
        let boundaries = &state.boundaries[col];
        let n = state.x.nrows();
        let srb = &state.precomputed_statistics.prefix_sums_srb[col];
        let sbb = &state.precomputed_statistics.prefix_sums_sbb[col];

        // Update stats for intervals [blo..=bhi+1] since a boundary affects two adjacent intervals
        let start_interval = blo;
        let end_interval = (bhi + 2).min(state.precomputed_statistics.interval_stats[col].len());

        for interval_idx in start_interval..end_interval {
            let start = if interval_idx == 0 {
                0
            } else {
                boundaries[interval_idx - 1]
            };
            let end = boundaries.get(interval_idx).copied().unwrap_or(n);
            let interval_n = end - start;

            let sum_rb = prefix_range(srb, start, end);
            let sum_bb = prefix_range(sbb, start, end);

            state.precomputed_statistics.interval_stats[col][interval_idx] =
                crate::grid::state::IntervalStats {
                    sum_rb,
                    sum_bb,
                    n: interval_n,
                };
        }
    }

    fn update_error_reductions_split_for_all_cols<'a>(
        &self,
        mut state: FittingState<'a>,
    ) -> FittingState<'a> {
        let n = state.x.nrows();
        for col in 0..state.boundaries.len() {
            self.update_error_reductions_split_for_col_range(&mut state, col, 0, n);
        }
        state
    }

    fn update_error_reductions_split_for_col_range(
        &self,
        state: &mut FittingState,
        col: usize,
        lo: usize,
        hi: usize,
    ) {
        let n = state.x.nrows();
        let mut start = 0usize;
        for &b in state.boundaries[col].iter().chain(once(&n)) {
            // Computes the error reductions for any interval that intersects with the updated points range

            let end = b;
            if end > lo {
                self.update_error_reductions_split_single_interval(
                    &state.precomputed_statistics.prefix_sums_srb[col],
                    &state.precomputed_statistics.prefix_sums_sbb[col],
                    &mut state.precomputed_statistics.update_pairs[col],
                    &mut state.precomputed_statistics.error_reductions_split[col],
                    &mut state.precomputed_statistics.error_reductions_split_pairs[col],
                    (start, end),
                );
            }
            start = end;
            if start > hi {
                break;
            }
        }
    }

    fn update_error_reductions_resplit_for_col_range(
        &self,
        state: &mut FittingState,
        col: usize,
        lo_boundary_idx: usize,
        hi_boundary_idx: usize,
    ) {
        let boundary_pos = &state.boundaries[col];
        if boundary_pos.is_empty() {
            return;
        }

        // Ensure all resplit caches are sized to the current number of boundaries
        let target_len = boundary_pos.len();
        if state.precomputed_statistics.error_reductions_resplit[col].len() < target_len {
            state.precomputed_statistics.error_reductions_resplit[col].resize(target_len, f64::NAN);
        }
        if state.precomputed_statistics.update_pairs_resplit[col].len() < target_len {
            state.precomputed_statistics.update_pairs_resplit[col]
                .resize(target_len, (f64::NAN, f64::NAN));
        }
        if state.precomputed_statistics.error_reductions_resplit_pairs[col].len() < target_len {
            state.precomputed_statistics.error_reductions_resplit_pairs[col]
                .resize(target_len, (f64::NAN, f64::NAN));
        }

        for i in lo_boundary_idx..=hi_boundary_idx {
            // Use interval stats directly (O(1) lookup instead of prefix_range computation)
            let left_stats = &state.precomputed_statistics.interval_stats[col][i];
            let right_stats = &state.precomputed_statistics.interval_stats[col][i + 1];

            let (update_a, update_b, err_reduction_a, err_reduction_b) = self
                .refinement_update_from_precomputed_statistics(
                    left_stats.sum_rb,
                    left_stats.sum_bb,
                    left_stats.n as f64,
                    right_stats.sum_rb,
                    right_stats.sum_bb,
                    right_stats.n as f64,
                );

            state.precomputed_statistics.error_reductions_resplit[col][i] =
                err_reduction_a + err_reduction_b;
            state.precomputed_statistics.update_pairs_resplit[col][i] = (update_a, update_b);
            state.precomputed_statistics.error_reductions_resplit_pairs[col][i] =
                (err_reduction_a, err_reduction_b);
        }
    }

    fn update_error_reductions_merge_for_col_range(
        &self,
        state: &mut FittingState,
        col: usize,
        lo_boundary_idx: usize,
        hi_boundary_idx: usize,
    ) {
        let boundary_pos = &state.boundaries[col];
        if boundary_pos.is_empty() {
            return;
        }

        for i in lo_boundary_idx..=hi_boundary_idx {
            // Use interval stats directly (O(1) lookup instead of prefix_range computation)
            let left_stats = &state.precomputed_statistics.interval_stats[col][i];
            let right_stats = &state.precomputed_statistics.interval_stats[col][i + 1];
            let value_left = state.grid_values[col][i];
            let value_right = state.grid_values[col][i + 1];

            let (c_new, err_reduction_merge) = self.merge_update_from_precomputed_statistics(
                left_stats.sum_rb,
                left_stats.sum_bb,
                right_stats.sum_rb,
                right_stats.sum_bb,
                value_left,
                value_right,
                left_stats.n as f64,
                right_stats.n as f64,
            );
            state.precomputed_statistics.error_reductions_merge[col][i] = err_reduction_merge;
            state.precomputed_statistics.update_pairs_merge[col][i] = c_new;
        }
    }

    fn update_error_reductions_split_single_interval(
        &self,
        srb: &[f64],
        sbb: &[f64],
        update_pairs: &mut [(f64, f64)],
        error_reductions: &mut [f64],
        error_reductions_pairs: &mut [(f64, f64)],
        spanned_interval: (usize, usize),
    ) {
        let (start, end) = spanned_interval;

        let srb_partial = &srb[start..end];
        let sbb_partial = &sbb[start..end];
        let last_srb = srb_partial.last().unwrap();
        let last_sbb = sbb_partial.last().unwrap();

        let start_sub_srb = if start > 0 { srb[start - 1] } else { 0.0 };
        let start_sub_sbb = if start > 0 { sbb[start - 1] } else { 0.0 };
        update_pairs[start] = (f64::NAN, f64::NAN);
        error_reductions[start] = f64::NAN;
        error_reductions_pairs[start] = (f64::NAN, f64::NAN);
        for i in 0..srb_partial.len() - 1 {
            if error_reductions[i + start + 1].is_nan() {
                continue;
            }
            let srb_i_left = srb_partial[i] - start_sub_srb;
            let sbb_i_left = sbb_partial[i] - start_sub_sbb;

            let srb_i_right = last_srb - srb_partial[i];
            let sbb_i_right = last_sbb - sbb_partial[i];

            let n_l = (i + 1) as f64;
            let n_r = (srb_partial.len() - i - 1) as f64;

            let (update_a, update_b, err_reduction_a, err_reduction_b) = self
                .refinement_update_from_precomputed_statistics(
                    srb_i_left,
                    sbb_i_left,
                    n_l,
                    srb_i_right,
                    sbb_i_right,
                    n_r,
                );

            update_pairs[i + start + 1] = (update_a, update_b);
            error_reductions[i + start + 1] = err_reduction_a + err_reduction_b;
            error_reductions_pairs[i + start + 1] = (err_reduction_a, err_reduction_b);
        }
    }

    fn get_error_reductions_both_intervals_resplit(
        &self,
        srb: &[f64],
        sbb: &[f64],
        spanned_intervals: (usize, usize, usize),
    ) -> (f64, f64, f64) {
        let (start, split, end) = spanned_intervals;

        #[allow(non_snake_case)]
        let rbL = prefix_range(srb, start, split);
        #[allow(non_snake_case)]
        let bbL = prefix_range(sbb, start, split);
        #[allow(non_snake_case)]
        let rbR = prefix_range(srb, split, end);
        #[allow(non_snake_case)]
        let bbR = prefix_range(sbb, split, end);

        let n_l = (split - start) as f64;
        let n_r = (end - split) as f64;
        let (update_a, update_b, err_reduction_a, err_reduction_b) =
            self.refinement_update_from_precomputed_statistics(rbL, bbL, n_l, rbR, bbR, n_r);

        (update_a, update_b, err_reduction_a + err_reduction_b)
    }

    fn get_error_reductions_both_intervals_merge(
        &self,
        srb: &[f64],
        sbb: &[f64],
        spanned_intervals: (usize, usize, usize),
        grid_value_left: f64,
        grid_value_right: f64,
    ) -> (f64, f64) {
        let (start, split, end) = spanned_intervals;

        #[allow(non_snake_case)]
        let rbL = prefix_range(srb, start, split);
        #[allow(non_snake_case)]
        let bbL = prefix_range(sbb, start, split);
        #[allow(non_snake_case)]
        let rbR = prefix_range(srb, split, end);
        #[allow(non_snake_case)]
        let bbR = prefix_range(sbb, split, end);
        let n_l = (split - start) as f64;
        let n_r = (end - split) as f64;
        let (update_a, err_reduction_a) = self.merge_update_from_precomputed_statistics(
            rbL,
            bbL,
            rbR,
            bbR,
            grid_value_left,
            grid_value_right,
            n_l,
            n_r,
        );
        (update_a, err_reduction_a)
    }

    pub fn alpha(&self) -> f64 {
        match self {
            RefinementStrategy::L2Refinement { alpha, .. } => *alpha,
            RefinementStrategy::L2RefinementHonest { alpha, .. } => *alpha,
            RefinementStrategy::HuberRefinement { alpha, .. } => *alpha,
            RefinementStrategy::HuberRefinementHonest { alpha, .. } => *alpha,
        }
    }

    pub fn weight(&self, res: f64) -> f64 {
        match self {
            RefinementStrategy::L2Refinement { .. } => 1.0,
            RefinementStrategy::L2RefinementHonest { .. } => 1.0,
            RefinementStrategy::HuberRefinement { c, .. } => huber_weighting(res, *c),
            RefinementStrategy::HuberRefinementHonest { c, .. } => huber_weighting(res, *c),
        }
    }

    /// Returns the prior sample size (tau_0) for parent anchoring.
    ///
    /// This represents "how many samples worth of confidence we have that
    /// children should equal their parent". With tau_0 = 30, a child interval
    /// with 10 samples will be heavily shrunk toward the parent, while a child
    /// with 100 samples will mostly trust its own data.
    pub fn prior_sample_size(&self) -> f64 {
        match self {
            RefinementStrategy::L2Refinement {
                prior_sample_size, ..
            } => *prior_sample_size,
            RefinementStrategy::L2RefinementHonest {
                prior_sample_size, ..
            } => *prior_sample_size,
            RefinementStrategy::HuberRefinement {
                prior_sample_size, ..
            } => *prior_sample_size,
            RefinementStrategy::HuberRefinementHonest {
                prior_sample_size, ..
            } => *prior_sample_size,
        }
    }

    pub fn update_clamp(&self) -> f64 {
        match self {
            RefinementStrategy::L2Refinement { update_clamp, .. } => *update_clamp,
            RefinementStrategy::L2RefinementHonest { update_clamp, .. } => *update_clamp,
            RefinementStrategy::HuberRefinement { update_clamp, .. } => *update_clamp,
            RefinementStrategy::HuberRefinementHonest { update_clamp, .. } => *update_clamp,
        }
    }

    /// Compute optimal multiplicative updates and error reduction gains for a split.
    ///
    /// Uses the new "prior sample size" (tau_0) approach for parent anchoring:
    /// - tau_0 represents "how many samples worth of confidence in the parent"
    /// - With tau_0 = 30, a child with 10 samples is heavily shrunk toward parent
    /// - With tau_0 = 30, a child with 100 samples mostly trusts its own data
    ///
    /// The update formula is:
    ///   m* = 1 + (tau * u_p + S_rb) / (S_bb + tau + alpha * n)
    ///
    /// where tau = tau_0 * avg_sbb (scale-invariant prior sample size).
    fn refinement_update_from_precomputed_statistics(
        &self,
        s_rb_left: f64,
        s_bb_left: f64,
        n_left: f64,
        s_rb_right: f64,
        s_bb_right: f64,
        n_right: f64,
    ) -> (f64, f64, f64, f64) {
        let alpha_left = self.alpha() * n_left;
        let alpha_right = self.alpha() * n_right;
        let tau_0 = self.prior_sample_size();

        let (left_stats, right_stats) = if tau_0 <= 0.0 {
            // No anchoring: use standard updates
            let left_stats = l2_update_unanchored(alpha_left, s_rb_left, s_bb_left);
            let right_stats = l2_update_unanchored(alpha_right, s_rb_right, s_bb_right);
            (left_stats, right_stats)
        } else {
            // NEW: Prior sample size approach
            //
            // tau_0 is the "prior sample size" - how many samples worth of confidence
            // we have that children should equal their parent.
            //
            // For scale invariance, we multiply by avg_sbb (average weight per sample):
            //   tau = tau_0 * (S_bb_total / n_total)
            //
            // This means tau has units of "weighted samples" like S_bb, making the
            // formula scale-invariant.

            let h_l = s_bb_left + alpha_left;
            let h_r = s_bb_right + alpha_right;
            let h_u = h_l + h_r;
            let n_total = n_left + n_right;

            // Compute parent (unified) update
            let r_u = s_rb_left + s_rb_right;
            let u_p = if h_u > 0.0 { r_u / h_u } else { 0.0 };

            // Scale-invariant tau: prior sample size * average weight per sample
            let avg_sbb = if n_total > 0.0 { h_u / n_total } else { 1.0 };
            let tau = tau_0 * avg_sbb;

            // The Bayesian update formula automatically gives more shrinkage to
            // smaller intervals: m* = (tau * u_p + S_rb) / (S_bb + tau + alpha)
            // When S_bb is small (few samples), tau dominates -> strong shrinkage
            // When S_bb is large (many samples), S_bb dominates -> trust data
            let left_stats = l2_update(alpha_left, tau, u_p, s_rb_left, s_bb_left);
            let right_stats = l2_update(alpha_right, tau, u_p, s_rb_right, s_bb_right);
            (left_stats, right_stats)
        };

        let (u_l, denom_l, numerator_l) = left_stats;
        let (u_r, denom_r, numerator_r) = right_stats;
        let m_l = u_l + 1.0;
        let m_r = u_r + 1.0;
        // Apply clamping to multipliers
        let update_clamp = self.update_clamp();
        if update_clamp.is_finite() {
            let m_l = clamp_multiplier_signed(m_l, update_clamp);
            let m_r = clamp_multiplier_signed(m_r, update_clamp);

            // Derive clamped additive steps and compute gains with clamped values
            let u_clamped_l = m_l - 1.0;
            let u_clamped_r = m_r - 1.0;
            let g_l = self.clamped_gain(u_clamped_l, s_rb_left, s_bb_left, numerator_l, denom_l);
            let g_r = self.clamped_gain(u_clamped_r, s_rb_right, s_bb_right, numerator_r, denom_r);
            (m_l, m_r, g_l, g_r)
        } else {
            let g_l = self.gain(u_l, s_rb_left, s_bb_left, numerator_l, denom_l);
            let g_r = self.gain(u_r, s_rb_right, s_bb_right, numerator_r, denom_r);
            (m_l, m_r, g_l, g_r)
        }
    }

    fn gain(&self, u: f64, s_rb: f64, s_bb: f64, numerator: f64, denominator: f64) -> f64 {
        match self {
            RefinementStrategy::L2Refinement { .. } => l2_gain_raw(u, s_rb, s_bb),
            RefinementStrategy::L2RefinementHonest { .. } => l2_gain_honest(denominator, numerator),
            RefinementStrategy::HuberRefinement { .. } => l2_gain_raw(u, s_rb, s_bb),
            RefinementStrategy::HuberRefinementHonest { .. } => {
                l2_gain_honest(denominator, numerator)
            }
        }
    }

    fn clamped_gain(&self, u: f64, s_rb: f64, s_bb: f64, numerator: f64, denominator: f64) -> f64 {
        match self {
            RefinementStrategy::L2Refinement { .. } => l2_gain_raw(u, s_rb, s_bb),
            RefinementStrategy::L2RefinementHonest { .. } => l2_gain_raw(u, numerator, denominator),
            RefinementStrategy::HuberRefinement { .. } => l2_gain_raw(u, s_rb, s_bb),
            RefinementStrategy::HuberRefinementHonest { .. } => {
                l2_gain_raw(u, numerator, denominator)
            }
        }
    }

    /// Compute the gain for setting the multiplier to zero (u = -1).
    pub fn gain_for_zero_multiplier(&self, s_rb: f64, s_bb: f64, n: f64) -> f64 {
        // When forcing multiplier to 0, the additive update is u = 0 - 1 = -1.
        //
        // For standard L2/Huber (unpenalized):
        //   gain = 2u S_rb - u^2 S_bb = 2(-1)S_rb - (-1)^2 S_bb = -2 S_rb - S_bb.
        //
        // For Honest/Penalized:
        //   The "denominator" includes alpha * n.
        //   clamped_gain calls l2_gain_raw(u, numerator, denominator).
        //   numerator = s_rb (roughly, ignoring anchoring for simple zeroing)
        //   denominator = s_bb + alpha * n.
        //   So gain = 2(-1)S_rb - (-1)^2 (S_bb + alpha*n) = -2 S_rb - S_bb - alpha*n.
        //
        // Note: This simplified calculation ignores parent anchoring (tau), which is
        // consistent with "zeroing out" relative to the current node without regularization.
        // If rigorous honest regularization is needed for the zeroing penalty, we include it.

        let u = -1.0;
        match self {
            RefinementStrategy::L2Refinement { .. }
            | RefinementStrategy::HuberRefinement { .. } => l2_gain_raw(u, s_rb, s_bb),
            RefinementStrategy::L2RefinementHonest { alpha, .. }
            | RefinementStrategy::HuberRefinementHonest { alpha, .. } => {
                let numerator = s_rb;
                let denominator = s_bb + alpha * n;
                l2_gain_raw(u, numerator, denominator)
            }
        }
    }

    fn merge_update_from_precomputed_statistics(
        &self,
        s_rb_left: f64,
        s_bb_left: f64,
        s_rb_right: f64,
        s_bb_right: f64,
        v_left: f64,
        v_right: f64,
        n_left: f64,
        n_right: f64,
    ) -> (f64, f64) {
        match self {
            RefinementStrategy::L2Refinement { .. } => unpenalized_merge(
                self.alpha(),
                s_rb_left,
                s_bb_left,
                s_rb_right,
                s_bb_right,
                v_left,
                v_right,
                n_left,
                n_right,
            ),
            RefinementStrategy::L2RefinementHonest { .. } => penalized_merge(
                self.alpha(),
                s_rb_left,
                s_bb_left,
                s_rb_right,
                s_bb_right,
                v_left,
                v_right,
                n_left,
                n_right,
            ),
            RefinementStrategy::HuberRefinement { .. } => unpenalized_merge(
                self.alpha(),
                s_rb_left,
                s_bb_left,
                s_rb_right,
                s_bb_right,
                v_left,
                v_right,
                n_left,
                n_right,
            ),
            RefinementStrategy::HuberRefinementHonest { .. } => penalized_merge(
                self.alpha(),
                s_rb_left,
                s_bb_left,
                s_rb_right,
                s_bb_right,
                v_left,
                v_right,
                n_left,
                n_right,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_clamp_when_infinite() {
        // Test that infinite update_clamp means no clamping
        let strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };

        // Construct stats so u_raw_l = 5.0, u_raw_r = -0.2
        // s_rb_left = 5.0, s_bb_left = 1.0, n_left = 1.0
        // s_rb_right = -0.2, s_bb_right = 1.0, n_right = 1.0
        let (m_l, m_r, _g_l, _g_r) = strategy.refinement_update_from_precomputed_statistics(
            5.0, 1.0, 1.0, // left: s_rb, s_bb, n
            -0.2, 1.0, 1.0, // right: s_rb, s_bb, n
        );

        // Should equal 1 + u_raw_l exactly (within fp tolerance)
        // u_raw_l = 5.0/1.0 = 5.0, so m_l should be 6.0
        assert!((m_l - 6.0).abs() < 1e-12);
        // u_raw_r = -0.2/1.0 = -0.2, so m_r should be 0.8
        assert!((m_r - 0.8).abs() < 1e-12);
    }

    #[test]
    fn test_clamps_multiplier_to_exp_range() {
        // Test that multipliers are clamped to [exp(-C), exp(C)] range
        let strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: 1.0,
        };

        // Choose stats giving u_raw=5.0 on left, -0.2 on right
        let (m_l, m_r, _, _) = strategy.refinement_update_from_precomputed_statistics(
            5.0, 1.0, 1.0, // left: s_rb, s_bb, n
            -0.2, 1.0, 1.0, // right: s_rb, s_bb, n
        );

        let _lo = (-1.0f64).exp(); // 0.367879...
        let hi = (1.0f64).exp(); // 2.718281...

        // Left side exceeded upper bound → clamped at hi
        assert!((m_l - hi).abs() < 1e-12);
        // Right side within bounds → unchanged: m_r ≈ 0.8
        assert!((m_r - 0.8).abs() < 1e-12);
    }

    #[test]
    fn test_signed_clamp_preserves_sign_and_bounds_magnitude() {
        // Test that signed clamping preserves sign and bounds magnitude
        let c = 2.0f64;
        let lo = (-c).exp(); // 0.1353
        let hi = (c).exp(); // 7.389

        let neg_big = clamp_multiplier_signed(-100.0, c);
        assert!(neg_big.is_sign_negative());
        assert!((neg_big.abs() - hi).abs() < 1e-12);

        let pos_tiny = clamp_multiplier_signed(1e-9, c);
        assert!(pos_tiny.is_sign_positive());
        assert!((pos_tiny - lo).abs() < 1e-12);

        // Test zero case
        let zero_clamped = clamp_multiplier_signed(0.0, c);
        assert!((zero_clamped - lo).abs() < 1e-12);

        // Test values within bounds (should be unchanged)
        let within_bounds = clamp_multiplier_signed(1.5, c);
        assert!((within_bounds - 1.5).abs() < 1e-12);

        let within_bounds_neg = clamp_multiplier_signed(-1.5, c);
        assert!((within_bounds_neg - (-1.5)).abs() < 1e-12);
    }

    #[test]
    fn test_gains_computed_with_clamped_step() {
        // Test that gains are computed using the clamped additive step, not the raw step
        let strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: 1.0,
        };

        // Create a case where u_raw would give larger gain than the clamped u
        let (m_l, m_r, g_l, g_r) = strategy.refinement_update_from_precomputed_statistics(
            5.0, 1.0, 1.0, // left: s_rb, s_bb, n
            -0.2, 1.0, 1.0, // right: s_rb, s_bb, n
        );

        // Gains should be computed with the actual clamped step that will be applied
        assert!(g_l.is_finite());
        assert!(g_r.is_finite());

        // The gain should reflect the actual improvement from the clamped step
        // For left side: u_clamped = exp(1.0) - 1 ≈ 1.718, s_rb = 5.0, s_bb = 1.0
        // g_l = 2 * 1.718 * 5.0 - 1.0 * 1.718^2 = 17.18 - 2.95 ≈ 14.23
        let expected_g_l = 2.0 * (m_l - 1.0) * 5.0 - 1.0 * (m_l - 1.0).powi(2);
        assert!((g_l - expected_g_l).abs() < 1e-10);

        // For right side: u_clamped = -0.2 (unchanged), s_rb = -0.2, s_bb = 1.0
        // g_r = 2 * (-0.2) * (-0.2) - 1.0 * (-0.2)^2 = 0.08 - 0.04 = 0.04
        let expected_g_r = 2.0 * (m_r - 1.0) * (-0.2) - 1.0 * (m_r - 1.0).powi(2);
        assert!((g_r - expected_g_r).abs() < 1e-10);
    }

    #[test]
    fn test_clamp_edge_cases() {
        // Test edge cases for clamping
        let strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: 0.5,
        };

        let _lo = (-0.5f64).exp(); // 0.6065
        let hi = (0.5f64).exp(); // 1.6487

        // Test with very large raw values
        let (m_l, m_r, _, _) = strategy.refinement_update_from_precomputed_statistics(
            1.0, 0.00001, 1.0, // left: very large u_raw = 1/0.00001
            -1.0, 0.00001, 1.0, // right: very large negative u_raw = -1/0.00001
        );

        // Both should be clamped to the bounds
        assert!((m_l - hi).abs() < 1e-12);
        assert!((m_r.abs() - hi).abs() < 1e-12);
        assert!(m_r.is_sign_negative());
    }
}
