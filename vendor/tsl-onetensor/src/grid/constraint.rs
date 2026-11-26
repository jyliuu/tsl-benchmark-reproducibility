use crate::grid::refinement::{prefix_range, RefinementStrategy};
use crate::grid::splitting::{
    map_position_to_allowed_interval_idx, Interval, ResplitCandidate, SplitCandidate,
};
use crate::grid::{
    action::FittingAction,
    state::{AffectedRange, FittingState},
};

/// Constraint state stored in FittingState
#[derive(Debug, Clone)]
pub struct ConstraintState {
    pub signed_axis: Option<u8>,
}

impl Default for ConstraintState {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintState {
    pub fn new() -> Self {
        Self { signed_axis: None }
    }
}

/// Grid constraint implementations
#[derive(Clone, Debug)]
pub enum GridConstraint {
    NoConstraint,
    /// Allows negative updates on exactly one axis (the "signed axis")
    /// All other axes must have non-negative updates after first decision
    OneSignConstraint,
    /// All updates must be non-negative after first decision
    /// Negative updates are clamped to 0 with gain recomputed
    AllPositiveConstraint,
}

impl GridConstraint {
    /// Check if a pair of update values violates the constraint
    #[inline]
    fn pair_violates_constraint(ua: f64, ub: f64) -> bool {
        ua < 0.0 || ub < 0.0
    }

    /// Check if a single update value violates the constraint
    #[inline]
    fn single_violates_constraint(v: f64) -> bool {
        v < 0.0
    }

    /// Mask out a pair-update candidate (split/resplit) - sets to NaN
    #[inline]
    fn mask_pair(er: &mut f64, updates: &mut (f64, f64)) {
        *er = f64::NAN;
        *updates = (f64::NAN, f64::NAN);
    }

    /// Mask out a single-update candidate (merge) - sets to NaN
    #[inline]
    fn mask_single(er: &mut f64, update: &mut f64) {
        *er = f64::NAN;
        *update = f64::NAN;
    }

    /// For OneSignConstraint: mask pair candidates on non-signed axes with negative updates
    fn mask_pair_candidates_one_sign<I>(
        c: usize,
        range: I,
        error_reductions: &mut [f64],
        update_pairs: &mut [(f64, f64)],
        signed_axis: Option<usize>,
    ) where
        I: Iterator<Item = usize>,
    {
        // If this is the signed axis, don't mask anything
        if signed_axis == Some(c) {
            return;
        }
        // For non-signed axes, mask candidates with any negative update
        for pos in range {
            if pos >= error_reductions.len() {
                continue;
            }
            let er = &mut error_reductions[pos];
            if er.is_nan() {
                continue;
            }
            let updates = &mut update_pairs[pos];
            if Self::pair_violates_constraint(updates.0, updates.1) {
                Self::mask_pair(er, updates);
            }
        }
    }

    /// For OneSignConstraint: mask single-update (merge) candidates on non-signed axes with negative updates
    fn mask_merge_candidates_one_sign<I>(
        c: usize,
        range: I,
        error_reductions: &mut [f64],
        updates: &mut [f64],
        signed_axis: Option<usize>,
    ) where
        I: Iterator<Item = usize>,
    {
        // If this is the signed axis, don't mask anything
        if signed_axis == Some(c) {
            return;
        }
        // For non-signed axes, mask candidates with negative update
        for pos in range {
            if pos >= error_reductions.len() {
                continue;
            }
            let er = &mut error_reductions[pos];
            if er.is_nan() {
                continue;
            }
            let update = &mut updates[pos];
            if Self::single_violates_constraint(*update) {
                Self::mask_single(er, update);
            }
        }
    }

    /// Filter split candidates for a specific range in a column
    fn filter_split_candidates<I>(
        &self,
        c: usize,
        range: I,
        state: &mut FittingState,
        refinement_strategy: Option<&RefinementStrategy>,
    ) where
        I: Iterator<Item = usize> + Clone,
    {
        match self {
            GridConstraint::NoConstraint => {}
            GridConstraint::OneSignConstraint => {
                let signed_axis = state.constraint_state.signed_axis.map(|a| a as usize);
                Self::mask_pair_candidates_one_sign(
                    c,
                    range,
                    &mut state.precomputed_statistics.error_reductions_split[c],
                    &mut state.precomputed_statistics.update_pairs[c],
                    signed_axis,
                );
            }
            GridConstraint::AllPositiveConstraint => {
                let first_decided = state.constraint_state.signed_axis.is_some();
                if !first_decided {
                    return;
                }
                let refinement_strategy = refinement_strategy
                    .expect("Refinement strategy required for AllPositiveConstraint filtering");

                for pos in range {
                    if pos >= state.precomputed_statistics.error_reductions_split[c].len() {
                        continue;
                    }
                    let er = &mut state.precomputed_statistics.error_reductions_split[c][pos];
                    if er.is_nan() {
                        continue;
                    }
                    let updates = &mut state.precomputed_statistics.update_pairs[c][pos];
                    let mut er_pairs =
                        state.precomputed_statistics.error_reductions_split_pairs[c][pos];

                    if let Some(interval_idx) = map_position_to_allowed_interval_idx(
                        &state.split_strategy_state.allowed_intervals[c],
                        pos,
                    ) {
                        let interval =
                            state.split_strategy_state.allowed_intervals[c][interval_idx];
                        let start = interval.start;
                        let end = interval.end();

                        if updates.0 < 0.0 {
                            if pos > start {
                                let srb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_srb[c],
                                    start,
                                    pos,
                                );
                                let sbb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_sbb[c],
                                    start,
                                    pos,
                                );
                                let n = (pos - start) as f64;
                                er_pairs.0 =
                                    refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);
                            } else {
                                er_pairs.0 = 0.0;
                            }
                            updates.0 = 0.0;
                        }

                        if updates.1 < 0.0 {
                            if pos < end {
                                let srb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_srb[c],
                                    pos,
                                    end,
                                );
                                let sbb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_sbb[c],
                                    pos,
                                    end,
                                );
                                let n = (end - pos) as f64;
                                er_pairs.1 =
                                    refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);
                            } else {
                                er_pairs.1 = 0.0;
                            }
                            updates.1 = 0.0;
                        }
                    } else {
                        if updates.0 < 0.0 {
                            er_pairs.0 = 0.0;
                            updates.0 = 0.0;
                        }
                        if updates.1 < 0.0 {
                            er_pairs.1 = 0.0;
                            updates.1 = 0.0;
                        }
                    }

                    *er = er_pairs.0 + er_pairs.1;
                    state.precomputed_statistics.error_reductions_split_pairs[c][pos] = er_pairs;
                }
            }
        }
    }

    /// Filter boundary candidates (resplit/merge) for a specific range in a column
    fn filter_boundary_candidates<I>(
        &self,
        c: usize,
        range: I,
        state: &mut FittingState,
        refinement_strategy: Option<&RefinementStrategy>,
    ) where
        I: Iterator<Item = usize> + Clone,
    {
        match self {
            GridConstraint::NoConstraint => {}
            GridConstraint::OneSignConstraint => {
                let signed_axis = state.constraint_state.signed_axis.map(|a| a as usize);

                // Resplits
                if !state.precomputed_statistics.error_reductions_resplit[c].is_empty() {
                    Self::mask_pair_candidates_one_sign(
                        c,
                        range.clone(),
                        &mut state.precomputed_statistics.error_reductions_resplit[c],
                        &mut state.precomputed_statistics.update_pairs_resplit[c],
                        signed_axis,
                    );
                }

                // Merges
                if !state.precomputed_statistics.error_reductions_merge[c].is_empty() {
                    Self::mask_merge_candidates_one_sign(
                        c,
                        range,
                        &mut state.precomputed_statistics.error_reductions_merge[c],
                        &mut state.precomputed_statistics.update_pairs_merge[c],
                        signed_axis,
                    );
                }
            }
            GridConstraint::AllPositiveConstraint => {
                let first_decided = state.constraint_state.signed_axis.is_some();
                if !first_decided {
                    return;
                }
                let refinement_strategy = refinement_strategy
                    .expect("Refinement strategy required for AllPositiveConstraint filtering");

                // Resplits
                if !state.precomputed_statistics.error_reductions_resplit[c].is_empty() {
                    for pos in range.clone() {
                        if pos >= state.precomputed_statistics.error_reductions_resplit[c].len() {
                            continue;
                        }
                        let er = &mut state.precomputed_statistics.error_reductions_resplit[c][pos];
                        if er.is_nan() {
                            continue;
                        }
                        let updates =
                            &mut state.precomputed_statistics.update_pairs_resplit[c][pos];
                        let mut er_pairs =
                            state.precomputed_statistics.error_reductions_resplit_pairs[c][pos];

                        if updates.0 < 0.0 {
                            let stats = &state.precomputed_statistics.interval_stats[c][pos];
                            er_pairs.0 = refinement_strategy.gain_for_zero_multiplier(
                                stats.sum_rb,
                                stats.sum_bb,
                                stats.n as f64,
                            );
                            updates.0 = 0.0;
                        }
                        if updates.1 < 0.0 {
                            let stats = &state.precomputed_statistics.interval_stats[c][pos + 1];
                            er_pairs.1 = refinement_strategy.gain_for_zero_multiplier(
                                stats.sum_rb,
                                stats.sum_bb,
                                stats.n as f64,
                            );
                            updates.1 = 0.0;
                        }

                        *er = er_pairs.0 + er_pairs.1;
                        state.precomputed_statistics.error_reductions_resplit_pairs[c][pos] =
                            er_pairs;
                    }
                }

                // Merges - always mask negative merge candidates for AllPositiveConstraint
                if !state.precomputed_statistics.error_reductions_merge[c].is_empty() {
                    for pos in range {
                        if pos >= state.precomputed_statistics.error_reductions_merge[c].len() {
                            continue;
                        }
                        let er = &mut state.precomputed_statistics.error_reductions_merge[c][pos];
                        if er.is_nan() {
                            continue;
                        }
                        let update = &mut state.precomputed_statistics.update_pairs_merge[c][pos];
                        if *update < 0.0 {
                            Self::mask_single(er, update);
                        }
                    }
                }
            }
        }
    }

    pub fn verify_all_positive_updates(&self, state: &FittingState) {
        let mut violated = false;
        for c in 0..state.precomputed_statistics.update_pairs.len() {
            let allowed_intervals = &state.split_strategy_state.allowed_intervals[c];
            let updates = &state.precomputed_statistics.update_pairs[c];
            for interval in allowed_intervals {
                for pos in interval.start..interval.end() {
                    let update = &updates[pos];
                    if update.0 < 0.0 || update.1 < 0.0 {
                        log::debug!(
                            "All positive split updates violated for column {}, position {}, update: {:?}, error reduction: {:?}",
                            c,
                            pos,
                            update,
                            state.precomputed_statistics.error_reductions_split[c][pos]
                        );
                        violated = true;
                    }
                }
            }
        }

        for (c, updates) in state
            .precomputed_statistics
            .update_pairs_resplit
            .iter()
            .enumerate()
        {
            for (pos, update) in updates.iter().enumerate() {
                if update.0 < 0.0 || update.1 < 0.0 {
                    violated = true;
                    log::debug!(
                        "All positive resplit updates violated for column {}, position {}, update: {:?}, error reduction: {:?}",
                        c,
                        pos,
                        update,
                        state.precomputed_statistics.error_reductions_resplit[c][pos]
                    );
                }
            }
        }

        for (c, updates) in state
            .precomputed_statistics
            .update_pairs_merge
            .iter()
            .enumerate()
        {
            for (pos, update) in updates.iter().enumerate() {
                if *update < 0.0 {
                    violated = true;
                    log::debug!(
                        "All positive merge updates violated for column {}, position {}, update: {:?}, error reduction: {:?}",
                        c,
                        pos,
                        update,
                        state.precomputed_statistics.error_reductions_merge[c][pos]
                    );
                }
            }
        }
        if !violated {
            log::debug!("All positive updates are valid");
        }
    }

    /// Filter error reduction caches for affected ranges in-place.
    /// This mutates the `state.precomputed_statistics` arrays directly.
    /// Optimized to use interval ranges directly, avoiding per-point binary searches.
    pub fn filter_error_reductions_for_affected(
        &self,
        state: &mut FittingState,
        affected_ranges: &[AffectedRange],
        refinement_strategy: &RefinementStrategy,
    ) {
        match self {
            GridConstraint::NoConstraint => {}
            GridConstraint::OneSignConstraint => {
                let signed_axis = state.constraint_state.signed_axis.map(|a| a as usize);
                for affected_range in affected_ranges {
                    let c = affected_range.col;
                    let (lo, hi) = affected_range.point_range;
                    let (blo, bhi) = affected_range.interval_range;

                    // Filter split candidates using point range
                    Self::mask_pair_candidates_one_sign(
                        c,
                        lo..=hi,
                        &mut state.precomputed_statistics.error_reductions_split[c],
                        &mut state.precomputed_statistics.update_pairs[c],
                        signed_axis,
                    );

                    // Filter boundary candidates using interval range
                    if !state.boundaries[c].is_empty() && blo <= bhi {
                        if !state.precomputed_statistics.error_reductions_resplit[c].is_empty() {
                            Self::mask_pair_candidates_one_sign(
                                c,
                                blo..=bhi,
                                &mut state.precomputed_statistics.error_reductions_resplit[c],
                                &mut state.precomputed_statistics.update_pairs_resplit[c],
                                signed_axis,
                            );
                        }
                        if !state.precomputed_statistics.error_reductions_merge[c].is_empty() {
                            Self::mask_merge_candidates_one_sign(
                                c,
                                blo..=bhi,
                                &mut state.precomputed_statistics.error_reductions_merge[c],
                                &mut state.precomputed_statistics.update_pairs_merge[c],
                                signed_axis,
                            );
                        }
                    }
                }
            }
            GridConstraint::AllPositiveConstraint => {
                // After first decision, clamp negative updates to 0 and recompute gains
                let first_decided = state.constraint_state.signed_axis.is_some();
                if !first_decided {
                    return;
                }
                for affected_range in affected_ranges {
                    let c = affected_range.col;
                    let (blo, bhi) = affected_range.interval_range;

                    // Iterate over affected allowed_interval indices
                    let allowed_intervals = &state.split_strategy_state.allowed_intervals[c];
                    for interval_idx in blo..=bhi {
                        // Get the actual allowed interval boundaries
                        let allowed_interval = &allowed_intervals[interval_idx];
                        let interval_start = allowed_interval.start;
                        let interval_end = allowed_interval.end();

                        // Filter all positions in this allowed interval
                        for pos in interval_start..interval_end {
                            let er =
                                &mut state.precomputed_statistics.error_reductions_split[c][pos];
                            if er.is_nan() {
                                continue;
                            }
                            let updates = &mut state.precomputed_statistics.update_pairs[c][pos];
                            let mut er_pairs =
                                state.precomputed_statistics.error_reductions_split_pairs[c][pos];

                            if updates.0 < 0.0 {
                                let srb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_srb[c],
                                    interval_start,
                                    pos,
                                );
                                let sbb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_sbb[c],
                                    interval_start,
                                    pos,
                                );
                                let n = (pos - interval_start) as f64;
                                er_pairs.0 =
                                    refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);

                                updates.0 = 0.0;
                            }

                            if updates.1 < 0.0 {
                                let srb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_srb[c],
                                    pos,
                                    interval_end,
                                );
                                let sbb = prefix_range(
                                    &state.precomputed_statistics.prefix_sums_sbb[c],
                                    pos,
                                    interval_end,
                                );
                                let n = (interval_end - pos) as f64;
                                er_pairs.1 =
                                    refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);
                                updates.1 = 0.0;
                            }

                            *er = er_pairs.0 + er_pairs.1;
                            state.precomputed_statistics.error_reductions_split_pairs[c][pos] =
                                er_pairs;
                        }
                    }

                    // Filter resplit and merge candidates - iterate over all boundaries
                    // Since prefix sums change can affect all boundaries, we check all of them
                    if !state.boundaries[c].is_empty() {
                        // Resplit candidates - iterate over all boundaries
                        let resplit_ers =
                            &mut state.precomputed_statistics.error_reductions_resplit[c];
                        let resplit_updates =
                            &mut state.precomputed_statistics.update_pairs_resplit[c];
                        let resplit_er_pairs =
                            &mut state.precomputed_statistics.error_reductions_resplit_pairs[c];

                        for (pos, (er, updates)) in resplit_ers
                            .iter_mut()
                            .zip(resplit_updates.iter_mut())
                            .enumerate()
                        {
                            if er.is_nan() {
                                continue;
                            }
                            let mut er_pairs = resplit_er_pairs[pos];

                            if updates.0 < 0.0 {
                                let stats = &state.precomputed_statistics.interval_stats[c][pos];
                                er_pairs.0 = refinement_strategy.gain_for_zero_multiplier(
                                    stats.sum_rb,
                                    stats.sum_bb,
                                    stats.n as f64,
                                );
                                updates.0 = 0.0;
                            }
                            if updates.1 < 0.0 {
                                let stats =
                                    &state.precomputed_statistics.interval_stats[c][pos + 1];
                                er_pairs.1 = refinement_strategy.gain_for_zero_multiplier(
                                    stats.sum_rb,
                                    stats.sum_bb,
                                    stats.n as f64,
                                );
                                updates.1 = 0.0;
                            }

                            *er = er_pairs.0 + er_pairs.1;
                            resplit_er_pairs[pos] = er_pairs;
                        }

                        // Merge candidates - iterate over all boundaries
                        let merge_ers = &mut state.precomputed_statistics.error_reductions_merge[c];
                        let merge_updates = &mut state.precomputed_statistics.update_pairs_merge[c];

                        for (er, update) in merge_ers.iter_mut().zip(merge_updates.iter_mut()) {
                            if er.is_nan() {
                                continue;
                            }
                            if *update < 0.0 {
                                Self::mask_single(er, update);
                            }
                        }
                    }
                }
            }
        }

        self.verify_all_positive_updates(&state);
    }

    /// Filter ALL error reduction caches globally (all columns, all positions).
    /// This is called when the signed axis is first set for AllPositiveConstraint
    /// to ensure all existing candidates are properly filtered.
    pub fn filter_error_reductions_globally(
        &self,
        state: &mut FittingState,
        refinement_strategy: &RefinementStrategy,
    ) {
        match self {
            GridConstraint::NoConstraint => (),
            GridConstraint::OneSignConstraint => {
                let signed_axis = state.constraint_state.signed_axis.map(|a| a as usize);
                let Some(signed) = signed_axis else {
                    return;
                };
                // Filter all columns except the signed axis
                for c in 0..state.p {
                    if c == signed {
                        continue; // Skip signed axis
                    }
                    // Filter split candidates
                    let n_points = state.precomputed_statistics.sorted_indices[c].len();
                    Self::mask_pair_candidates_one_sign(
                        c,
                        0..n_points,
                        &mut state.precomputed_statistics.error_reductions_split[c],
                        &mut state.precomputed_statistics.update_pairs[c],
                        signed_axis,
                    );
                    // Filter resplit candidates
                    if !state.precomputed_statistics.error_reductions_resplit[c].is_empty() {
                        let n_intervals =
                            state.precomputed_statistics.error_reductions_resplit[c].len();
                        Self::mask_pair_candidates_one_sign(
                            c,
                            0..n_intervals,
                            &mut state.precomputed_statistics.error_reductions_resplit[c],
                            &mut state.precomputed_statistics.update_pairs_resplit[c],
                            signed_axis,
                        );
                    }
                    // Filter merge candidates
                    if !state.precomputed_statistics.error_reductions_merge[c].is_empty() {
                        let n_intervals =
                            state.precomputed_statistics.error_reductions_merge[c].len();
                        Self::mask_merge_candidates_one_sign(
                            c,
                            0..n_intervals,
                            &mut state.precomputed_statistics.error_reductions_merge[c],
                            &mut state.precomputed_statistics.update_pairs_merge[c],
                            signed_axis,
                        );
                    }
                }
            }
            GridConstraint::AllPositiveConstraint => {
                let first_decided = state.constraint_state.signed_axis.is_some();
                if !first_decided {
                    return;
                }
                // Filter all columns
                for c in 0..state.p {
                    // Filter split candidates
                    // Optimize by iterating only over allowed intervals
                    let allowed_intervals = &state.split_strategy_state.allowed_intervals[c];
                    for interval in allowed_intervals {
                        let start = interval.start;
                        let end = interval.end();

                        for pos in start..end {
                            let er =
                                &mut state.precomputed_statistics.error_reductions_split[c][pos];
                            if er.is_nan() {
                                continue;
                            }
                            let updates = &mut state.precomputed_statistics.update_pairs[c][pos];
                            let mut er_pairs =
                                state.precomputed_statistics.error_reductions_split_pairs[c][pos];

                            // If the left update is negative, set m=0 and recompute its gain.
                            if updates.0 < 0.0 {
                                if pos > start {
                                    let srb = prefix_range(
                                        &state.precomputed_statistics.prefix_sums_srb[c],
                                        start,
                                        pos,
                                    );
                                    let sbb = prefix_range(
                                        &state.precomputed_statistics.prefix_sums_sbb[c],
                                        start,
                                        pos,
                                    );
                                    let n = (pos - start) as f64;
                                    er_pairs.0 =
                                        refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);
                                } else {
                                    er_pairs.0 = 0.0;
                                }
                                updates.0 = 0.0;
                            }

                            // If the right update is negative, set m=0 and recompute its gain.
                            if updates.1 < 0.0 {
                                if pos < end {
                                    let srb = prefix_range(
                                        &state.precomputed_statistics.prefix_sums_srb[c],
                                        pos,
                                        end,
                                    );
                                    let sbb = prefix_range(
                                        &state.precomputed_statistics.prefix_sums_sbb[c],
                                        pos,
                                        end,
                                    );
                                    let n = (end - pos) as f64;
                                    er_pairs.1 =
                                        refinement_strategy.gain_for_zero_multiplier(srb, sbb, n);
                                } else {
                                    er_pairs.1 = 0.0;
                                }
                                updates.1 = 0.0;
                            }

                            *er = er_pairs.0 + er_pairs.1;
                            state.precomputed_statistics.error_reductions_split_pairs[c][pos] =
                                er_pairs;
                        }
                    }
                    // Filter resplit candidates
                    if !state.precomputed_statistics.error_reductions_resplit[c].is_empty() {
                        for pos in 0..state.precomputed_statistics.error_reductions_resplit[c].len()
                        {
                            let er =
                                &mut state.precomputed_statistics.error_reductions_resplit[c][pos];
                            if er.is_nan() {
                                continue;
                            }
                            let updates =
                                &mut state.precomputed_statistics.update_pairs_resplit[c][pos];
                            let mut er_pairs =
                                state.precomputed_statistics.error_reductions_resplit_pairs[c][pos];

                            // Recompute gain for zeroing negative sides using interval stats
                            if updates.0 < 0.0 {
                                let stats = &state.precomputed_statistics.interval_stats[c][pos];
                                er_pairs.0 = refinement_strategy.gain_for_zero_multiplier(
                                    stats.sum_rb,
                                    stats.sum_bb,
                                    stats.n as f64,
                                );
                                updates.0 = 0.0;
                            }
                            if updates.1 < 0.0 {
                                let stats =
                                    &state.precomputed_statistics.interval_stats[c][pos + 1];
                                er_pairs.1 = refinement_strategy.gain_for_zero_multiplier(
                                    stats.sum_rb,
                                    stats.sum_bb,
                                    stats.n as f64,
                                );
                                updates.1 = 0.0;
                            }

                            *er = er_pairs.0 + er_pairs.1;
                            state.precomputed_statistics.error_reductions_resplit_pairs[c][pos] =
                                er_pairs;
                        }
                    }
                    // Filter merge candidates - always mask for AllPositiveConstraint
                    if !state.precomputed_statistics.error_reductions_merge[c].is_empty() {
                        for pos in 0..state.precomputed_statistics.error_reductions_merge[c].len() {
                            let er =
                                &mut state.precomputed_statistics.error_reductions_merge[c][pos];
                            if er.is_nan() {
                                continue;
                            }
                            let update =
                                &mut state.precomputed_statistics.update_pairs_merge[c][pos];
                            if *update < 0.0 {
                                Self::mask_single(er, update);
                            }
                        }
                    }
                }
            }
        }
        self.verify_all_positive_updates(&state);
    }

    /// Find best negative-producing candidate in given error_reductions and update_pairs
    fn find_best_in_cache(
        error_reductions: &[Vec<f64>],
        update_pairs: &[Vec<(f64, f64)>],
    ) -> Option<(usize, usize, f64)> {
        // Returns (col, index, error_reduction)
        let mut best: Option<(usize, usize, f64)> = None;
        let mut best_er = f64::NEG_INFINITY;

        for (col, (ers, ups)) in error_reductions.iter().zip(update_pairs.iter()).enumerate() {
            for (idx, (&er, &(ua, ub))) in ers.iter().zip(ups.iter()).enumerate() {
                if !er.is_nan() && Self::pair_violates_constraint(ua, ub) && er > best_er {
                    best_er = er;
                    best = Some((col, idx, er));
                }
            }
        }

        best
    }

    fn find_best_split_in_cache(
        allowed_intervals: &[Vec<Interval>],
        error_reductions: &[Vec<f64>],
        update_pairs: &[Vec<(f64, f64)>],
    ) -> Option<(usize, usize, f64)> {
        // Returns (col, index, error_reduction)
        let mut best: Option<(usize, usize, f64)> = None;
        for (col, intervals) in allowed_intervals.iter().enumerate() {
            for interval in intervals.iter() {
                for index in interval.start..interval.end() {
                    let err_reduction = error_reductions[col][index];
                    if !err_reduction.is_nan()
                        && Self::pair_violates_constraint(
                            update_pairs[col][index].0,
                            update_pairs[col][index].1,
                        )
                        && best
                            .as_ref()
                            .is_none_or(|current_best| err_reduction > current_best.2)
                    {
                        best = Some((col, index, err_reduction));
                    }
                }
            }
        }

        best
    }

    /// Find the best negative-producing candidate across split and resplit caches
    fn find_best_negative_candidate(state: &FittingState) -> Option<FittingAction> {
        // Returns (col, index, error_reduction, is_resplit)
        let best_split = Self::find_best_split_in_cache(
            &state.split_strategy_state.allowed_intervals,
            &state.precomputed_statistics.error_reductions_split,
            &state.precomputed_statistics.update_pairs,
        );
        let best_resplit = Self::find_best_in_cache(
            &state.precomputed_statistics.error_reductions_resplit,
            &state.precomputed_statistics.update_pairs_resplit,
        );

        // Compare and return the best overall
        let fitting_action = match (&best_split, &best_resplit) {
            (Some((_, _, er_split)), Some((_, _, er_resplit))) => {
                if er_split >= er_resplit {
                    best_split.as_ref().map(|(c, i, er)| {
                        let allowed_interval_idx = map_position_to_allowed_interval_idx(
                            &state.split_strategy_state.allowed_intervals[*c],
                            *i,
                        )
                        .unwrap();
                        FittingAction::ApplySplit {
                            split: SplitCandidate {
                                col: *c,
                                index: *i,
                                error_reduction: *er,
                                allowed_interval_idx,
                                update_a: state.precomputed_statistics.update_pairs[*c][*i].0,
                                update_b: state.precomputed_statistics.update_pairs[*c][*i].1,
                            },
                        }
                    })
                } else {
                    best_resplit
                        .as_ref()
                        .map(|(c, i, er)| FittingAction::ApplyResplit {
                            resplit: ResplitCandidate {
                                col: *c,
                                index: state.boundaries[*c][*i],
                                error_reduction: *er,
                                interval_idx: *i,
                                update_a: state.precomputed_statistics.update_pairs_resplit[*c][*i]
                                    .0,
                                update_b: state.precomputed_statistics.update_pairs_resplit[*c][*i]
                                    .1,
                            },
                        })
                }
            }
            (Some(_), None) => best_split.as_ref().map(|(c, i, er)| {
                let allowed_interval_idx = map_position_to_allowed_interval_idx(
                    &state.split_strategy_state.allowed_intervals[*c],
                    *i,
                )
                .unwrap();
                FittingAction::ApplySplit {
                    split: SplitCandidate {
                        col: *c,
                        index: *i,
                        error_reduction: *er,
                        allowed_interval_idx,
                        update_a: state.precomputed_statistics.update_pairs[*c][*i].0,
                        update_b: state.precomputed_statistics.update_pairs[*c][*i].1,
                    },
                }
            }),
            (None, Some(_)) => {
                best_resplit
                    .as_ref()
                    .map(|(c, i, er)| FittingAction::ApplyResplit {
                        resplit: ResplitCandidate {
                            col: *c,
                            index: state.boundaries[*c][*i],
                            error_reduction: *er,
                            interval_idx: *i,
                            update_a: state.precomputed_statistics.update_pairs_resplit[*c][*i].0,
                            update_b: state.precomputed_statistics.update_pairs_resplit[*c][*i].1,
                        },
                    })
            }
            (None, None) => None,
        };
        fitting_action
    }

    // Helper: find best both-same-sign candidate across split and resplit
    // Accepts candidates where both updates have the same sign (both positive or both negative)
    fn find_best_both_same_sign_candidate(state: &FittingState) -> Option<FittingAction> {
        let mut best_action: Option<(FittingAction, f64)> = None;
        // Split
        for (c, intervals) in state
            .split_strategy_state
            .allowed_intervals
            .iter()
            .enumerate()
        {
            for interval in intervals.iter() {
                for i in interval.start..interval.end() {
                    let er = state.precomputed_statistics.error_reductions_split[c][i];
                    if er.is_nan() {
                        continue;
                    }
                    let (ua, ub) = state.precomputed_statistics.update_pairs[c][i];
                    let both_nonneg = ua >= 0.0 && ub >= 0.0;
                    let both_neg = ua < 0.0 && ub < 0.0;
                    if (both_nonneg || both_neg)
                        && best_action.as_ref().is_none_or(|(_, ber)| er > *ber)
                    {
                        let allowed_interval_idx = map_position_to_allowed_interval_idx(
                            &state.split_strategy_state.allowed_intervals[c],
                            i,
                        )
                        .unwrap();
                        best_action = Some((
                            FittingAction::ApplySplit {
                                split: SplitCandidate {
                                    col: c,
                                    index: i,
                                    error_reduction: er,
                                    allowed_interval_idx,
                                    update_a: ua,
                                    update_b: ub,
                                },
                            },
                            er,
                        ));
                    }
                }
            }
        }
        best_action.map(|(a, _)| a)
    }

    // Helper: find best mixed-sign candidate across split and resplit
    // Returns the candidate where one interval has the highest error reduction
    // Returns (action, which_side: true for left/update_a, false for right/update_b, error_reduction)
    fn find_best_mixed_sign_candidate(state: &FittingState) -> Option<(FittingAction, bool, f64)> {
        use crate::grid::splitting::map_position_to_allowed_interval_idx;
        let mut best: Option<(FittingAction, bool, f64)> = None;

        // Split candidates
        for (c, intervals) in state
            .split_strategy_state
            .allowed_intervals
            .iter()
            .enumerate()
        {
            for interval in intervals.iter() {
                for i in interval.start..interval.end() {
                    let er_total = state.precomputed_statistics.error_reductions_split[c][i];
                    if er_total.is_nan() {
                        continue;
                    }
                    let (ua, ub) = state.precomputed_statistics.update_pairs[c][i];
                    let (er_a, er_b) =
                        state.precomputed_statistics.error_reductions_split_pairs[c][i];

                    // Check if this is a mixed-sign candidate
                    let both_nonneg = ua >= 0.0 && ub >= 0.0;
                    let both_neg = ua < 0.0 && ub < 0.0;
                    if both_nonneg || both_neg {
                        continue; // Not mixed-sign
                    }

                    // Find which interval has higher error reduction
                    let (best_er, use_left) = if er_a > er_b {
                        (er_a, true)
                    } else {
                        (er_b, false)
                    };

                    // Check if this is better than current best
                    if best.as_ref().is_none_or(|(_, _, ber)| best_er > *ber) {
                        let allowed_interval_idx = map_position_to_allowed_interval_idx(
                            &state.split_strategy_state.allowed_intervals[c],
                            i,
                        )
                        .unwrap();
                        let action = FittingAction::ApplySplit {
                            split: SplitCandidate {
                                col: c,
                                index: i,
                                error_reduction: er_total,
                                allowed_interval_idx,
                                update_a: ua,
                                update_b: ub,
                            },
                        };
                        best = Some((action, use_left, best_er));
                    }
                }
            }
        }
        best
    }

    /// Helper for AllPositiveConstraint: wrap action with first decision handling.
    /// If the action is both-negative, flips scaling to -1.0 and converts updates to absolute values.
    /// If use_single_interval is Some(true/false), applies only that interval's update (sets other to 0).
    /// Otherwise, accepts the action as-is.
    fn wrap_first_decision_action(
        col: usize,
        action: FittingAction,
        use_single_interval: Option<bool>,
    ) -> FittingAction {
        // Extract updates to check if both negative
        let (ua, ub) = match &action {
            FittingAction::ApplySplit { split } => (split.update_a, split.update_b),
            _ => panic!("Expected ApplySplit or ApplyResplit, got {:?}", action),
        };

        let use_right = use_single_interval.unwrap_or(true);
        let use_left = use_single_interval.unwrap_or(true);

        let needs_flip = ua < 0.0 || ub < 0.0;

        let update_a = if use_right { ua * ua.signum() } else { 0.0 };
        let update_b = if use_left { ub * ub.signum() } else { 0.0 };

        let adjusted = match action {
            FittingAction::ApplySplit { mut split } => {
                split.update_a = update_a;
                split.update_b = update_b;
                FittingAction::ApplySplit { split }
            }
            _ => action,
        };

        if needs_flip {
            FittingAction::Composite {
                actions: vec![
                    FittingAction::SetSignedAxis { col },
                    FittingAction::ApplyScaling { factor: -1.0 },
                    adjusted,
                ],
            }
        } else {
            FittingAction::Composite {
                actions: vec![FittingAction::SetSignedAxis { col }, adjusted],
            }
        }
    }

    /// Pure function to check if override is needed and return unified action
    /// Returns a single action that may be composite (setting signed axis + applying split)
    pub fn check_and_propose_override(
        &self,
        state: &FittingState,
        proposed: FittingAction,
    ) -> FittingAction {
        match self {
            GridConstraint::NoConstraint => proposed,
            GridConstraint::OneSignConstraint { .. } => {
                // Only override if no signed axis is set yet
                if state.constraint_state.signed_axis.is_some() {
                    return proposed;
                }

                // Extract updates from proposed action
                let (col, ua, ub) = match &proposed {
                    FittingAction::ApplySplit { split: s } => (s.col, s.update_a, s.update_b),
                    FittingAction::ApplyResplit { resplit: r } => (r.col, r.update_a, r.update_b),
                    _ => return proposed,
                };

                // If proposed action doesn't produce negatives, accept it
                if ua >= 0.0 && ub >= 0.0 {
                    let action = FittingAction::Composite {
                        actions: vec![FittingAction::SetSignedAxis { col }, proposed],
                    };
                    log::debug!("OneSign: accepting proposed action; action={:#?}", action);
                    return action;
                }

                // Find best negative-producing candidate to override with
                let best_candidate = Self::find_best_negative_candidate(state);

                let action = best_candidate.unwrap_or(proposed);
                FittingAction::Composite {
                    actions: vec![FittingAction::SetSignedAxis { col }, action],
                }
            }
            GridConstraint::AllPositiveConstraint { .. } => {
                let first_decided = state.constraint_state.signed_axis.is_some();
                if first_decided {
                    return proposed;
                }

                // Extract updates from proposed action
                let (col, ua, ub) = match &proposed {
                    FittingAction::ApplySplit { split: s } => (s.col, s.update_a, s.update_b),
                    FittingAction::ApplyResplit { resplit: r } => (r.col, r.update_a, r.update_b),
                    _ => return proposed,
                };

                let proposed_both_neg = ua < 0.0 && ub < 0.0;

                // Case 1: Find best same-sign candidate (both positive or both negative)
                if let Some(best) = Self::find_best_both_same_sign_candidate(state) {
                    return Self::wrap_first_decision_action(col, best, None);
                }

                // Case 2: Find best mixed-sign candidate (one positive, one negative)
                if let Some((best_action, use_left, best_er)) =
                    Self::find_best_mixed_sign_candidate(state)
                {
                    log::debug!(
                        "AllPositive: found mixed-sign candidate; use_left={}, best_er={:.6}",
                        use_left,
                        best_er
                    );
                    return Self::wrap_first_decision_action(col, best_action, Some(use_left));
                }

                // Case 4: Fallback to proposed if it's both negative
                if proposed_both_neg {
                    return Self::wrap_first_decision_action(col, proposed, None);
                }

                // Case 5: No valid candidate found - terminate
                log::info!(
                    "AllPositive: terminating; reason='No suitable candidate found at first decision'"
                );
                FittingAction::Terminate {
                    reason: "No suitable candidate found at first decision".to_string(),
                }
            }
        }
    }
}
