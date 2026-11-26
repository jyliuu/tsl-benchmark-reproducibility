use crate::grid::{
    action::FittingAction,
    constraint::GridConstraint,
    refinement::RefinementStrategy,
    splitting::{MergeCandidate, ResplitCandidate, SplitCandidate, SplitStrategy},
    state::{AffectedRange, FittingState},
};

#[cfg(feature = "evo-logging")]
use crate::grid::logging_helpers::create_raw_split_event;

/// Central reducer function that consumes state and action
/// Returns the new state (using move semantics, no cloning)
pub fn fitting_reducer<'a>(
    state: FittingState<'a>,
    action: FittingAction,
    refinement_strategy: &RefinementStrategy,
    split_strategy: &SplitStrategy,
    constraint: &GridConstraint,
) -> FittingState<'a> {
    match action {
        FittingAction::SetSignedAxis { col } => {
            reduce_set_signed_axis(state, col, constraint, refinement_strategy)
        }
        FittingAction::ApplyScaling { factor } => reduce_apply_scaling(state, factor),
        FittingAction::Terminate { reason } => reduce_terminate(state, reason),
        FittingAction::Composite { actions } => reduce_composite(
            state,
            actions,
            refinement_strategy,
            split_strategy,
            constraint,
        ),
        FittingAction::ApplyMerge { .. }
        | FittingAction::ApplyResplit { .. }
        | FittingAction::ApplySplit { .. } => reduce_apply_transformation(
            state,
            action,
            refinement_strategy,
            split_strategy,
            constraint,
        ),
    }
}

/// Apply a split/resplit/merge with all associated side effects
/// This combines: update_tree + forbid_around_split + update_statistics
fn reduce_apply_transformation<'a>(
    mut state: FittingState<'a>,
    transformation: FittingAction,
    refinement_strategy: &RefinementStrategy,
    split_strategy: &SplitStrategy,
    constraint: &GridConstraint,
) -> FittingState<'a> {
    #[cfg(feature = "evo-logging")]
    let old_error = state.current_error;

    // Clone the action before transformation to avoid borrowing issues
    #[cfg(feature = "evo-logging")]
    let action_for_logging = transformation.clone();

    // Step 1: Update tree structure (insert/remove/update boundaries and grid_values)

    state = match transformation {
        FittingAction::ApplySplit {
            split: split_candidate,
        } => {
            let idx = split_candidate.index;
            let col = split_candidate.col;
            let interval_idx = state.boundaries[col].partition_point(|&b| b <= idx);
            let original_affected_interval = state.interval_range(col, interval_idx);
            let left_multiplier = split_candidate.update_a;
            let right_multiplier = split_candidate.update_b;

            state = reduce_grid_split(state, left_multiplier, right_multiplier, col, idx);
            let affected_ranges = state.get_affected_ranges(col, original_affected_interval);

            state = reduce_grid_predictions_and_residuals(
                state,
                col,
                idx,
                &original_affected_interval,
                left_multiplier,
                right_multiplier,
            );

            state = reduce_grid_statistics_and_refresh_caches(
                state,
                col,
                &original_affected_interval,
                &affected_ranges,
                refinement_strategy,
            );

            state = apply_constraint_filters_for_affected(
                state,
                &affected_ranges,
                constraint,
                refinement_strategy,
            );
            state = reduce_forbid_around_split(state, &split_candidate, split_strategy);
            state = reduce_loop_state_for_split(state, &split_candidate);
            state
        }
        FittingAction::ApplyMerge {
            merge: merge_candidate,
        } => {
            let col = merge_candidate.col;
            let interval_idx = merge_candidate.interval_idx;
            let index = merge_candidate.index;
            let interval_left_and_right = state.interval_range_left_and_right(col, interval_idx);
            let original_affected_interval = (interval_left_and_right.0, interval_left_and_right.2);
            let v_left = state.grid_values[col][interval_idx];
            let v_right = state.grid_values[col][interval_idx + 1];
            let v_new = merge_candidate.v_new;

            let left_multiplier = v_new / v_left;
            let right_multiplier = v_new / v_right;
            state = reduce_grid_merge(state, v_new, col, interval_idx);
            let affected_ranges = state.get_affected_ranges(col, original_affected_interval);

            state = reduce_grid_predictions_and_residuals(
                state,
                col,
                index,
                &original_affected_interval,
                left_multiplier,
                right_multiplier,
            );
            state = reduce_grid_statistics_and_refresh_caches(
                state,
                col,
                &original_affected_interval,
                &affected_ranges,
                refinement_strategy,
            );
            state = apply_constraint_filters_for_affected(
                state,
                &affected_ranges,
                constraint,
                refinement_strategy,
            );

            state = reduce_loop_state_for_merge(state, &merge_candidate);
            state
        }
        FittingAction::ApplyResplit {
            resplit: resplit_candidate,
        } => {
            let col = resplit_candidate.col;
            let interval_idx = resplit_candidate.interval_idx;
            let index = resplit_candidate.index;
            let interval_left_and_right = state.interval_range_left_and_right(col, interval_idx);
            let original_affected_interval = (interval_left_and_right.0, interval_left_and_right.2);
            let left_multiplier = resplit_candidate.update_a;
            let right_multiplier = resplit_candidate.update_b;
            state =
                reduce_grid_resplit(state, left_multiplier, right_multiplier, col, interval_idx);
            let affected_ranges = state.get_affected_ranges(col, original_affected_interval);

            state = reduce_grid_predictions_and_residuals(
                state,
                col,
                index,
                &original_affected_interval,
                left_multiplier,
                right_multiplier,
            );

            state = reduce_grid_statistics_and_refresh_caches(
                state,
                col,
                &original_affected_interval,
                &affected_ranges,
                refinement_strategy,
            );

            state = apply_constraint_filters_for_affected(
                state,
                &affected_ranges,
                constraint,
                refinement_strategy,
            );
            state = reduce_loop_state_for_resplit(state, &resplit_candidate);
            state
        }
        _ => unreachable!(),
    };

    // Simple logging (if enabled) - create event after transformation to get actual state values
    #[cfg(feature = "evo-logging")]
    if state.logging_state.is_some() {
        // Create logging event after transformation to get actual state values
        let raw_event = create_raw_split_event(&state, &action_for_logging, old_error);
        if let Some(ref mut logging_state) = &mut state.logging_state {
            logging_state.events.push(raw_event);
        }

        // Skip component snapshots during fitting - add at end in convert_state_to_result
    }

    state
}

/// Update tree structure: boundaries and grid_values
fn reduce_grid_split(
    mut state: FittingState<'_>,
    left_multiplier: f64,
    right_multiplier: f64,
    col: usize,
    index: usize,
) -> FittingState<'_> {
    let insert_at = state.boundaries[col].partition_point(|&b| b <= index);

    // Insert new boundary at the correct position
    state.boundaries[col].insert(insert_at, index);

    // Update grid values - split the interval at the correct slot
    let old_value = state.grid_values[col][insert_at];
    state.grid_values[col][insert_at] = old_value * left_multiplier;
    state.grid_values[col].insert(insert_at + 1, old_value * right_multiplier);

    // Insert placeholders for resplit/merge statistics aligned with the new boundary
    state.precomputed_statistics.error_reductions_resplit[col].insert(insert_at, f64::NAN);
    state.precomputed_statistics.update_pairs_resplit[col].insert(insert_at, (f64::NAN, f64::NAN));
    state.precomputed_statistics.error_reductions_resplit_pairs[col]
        .insert(insert_at, (f64::NAN, f64::NAN));
    state.precomputed_statistics.error_reductions_merge[col].insert(insert_at, f64::NAN);
    state.precomputed_statistics.update_pairs_merge[col].insert(insert_at, f64::NAN);

    // Split interval stats: insert placeholder for the new right interval
    // (actual values will be computed in update_statistics)
    state.precomputed_statistics.interval_stats[col]
        .insert(insert_at + 1, crate::grid::state::IntervalStats::default());

    state
}

fn reduce_grid_resplit(
    mut state: FittingState<'_>,
    left_multiplier: f64,
    right_multiplier: f64,
    col: usize,
    interval_idx: usize,
) -> FittingState<'_> {
    state.grid_values[col][interval_idx] *= left_multiplier;
    state.grid_values[col][interval_idx + 1] *= right_multiplier;

    state
}

fn reduce_grid_merge(
    mut state: FittingState<'_>,
    v_new: f64,
    col: usize,
    interval_idx: usize,
) -> FittingState<'_> {
    state.boundaries[col].remove(interval_idx);

    // Merge grid values (update left, remove right)
    state.grid_values[col][interval_idx] = v_new;
    state.grid_values[col].remove(interval_idx + 1);

    // Remove resplit/merge statistics
    state.precomputed_statistics.error_reductions_resplit[col].remove(interval_idx);
    state.precomputed_statistics.update_pairs_resplit[col].remove(interval_idx);
    state.precomputed_statistics.error_reductions_resplit_pairs[col].remove(interval_idx);
    state.precomputed_statistics.error_reductions_merge[col].remove(interval_idx);
    state.precomputed_statistics.update_pairs_merge[col].remove(interval_idx);

    // Merge interval stats: remove right interval, update left in update_statistics
    state.precomputed_statistics.interval_stats[col].remove(interval_idx + 1);

    state
}

/// Update predictions and residuals for affected points
fn reduce_grid_predictions_and_residuals<'a>(
    mut state: FittingState<'a>,
    col: usize,
    index: usize,
    original_affected_interval: &(usize, usize),
    left_multiplier: f64,
    right_multiplier: f64,
) -> FittingState<'a> {
    let &(start, end) = original_affected_interval;

    let left_grid_points = &state.precomputed_statistics.sorted_indices[col][start..index];
    let right_grid_points = &state.precomputed_statistics.sorted_indices[col][index..end];

    // Update predictions for left interval
    for &i in left_grid_points {
        let y_hat_old = state.y_hat[i];
        let new_y_hat = y_hat_old * left_multiplier;
        let residual = state.labels[i] - new_y_hat;
        state.y_hat[i] = new_y_hat;
        state.residuals[i] = residual;
    }

    // Update predictions for right interval
    for &i in right_grid_points {
        let y_hat_old = state.y_hat[i];
        let new_y_hat = y_hat_old * right_multiplier;
        let residual = state.labels[i] - new_y_hat;
        state.y_hat[i] = new_y_hat;
        state.residuals[i] = residual;
    }

    state
}

/// Forbid splits around the given position (ported from SplitStrategy::forbid_around_split)
fn reduce_forbid_around_split<'a>(
    state: FittingState<'a>,
    split_candidate: &SplitCandidate,
    split_strategy: &SplitStrategy,
) -> FittingState<'a> {
    split_strategy.forbid_around_split(state, split_candidate)
}

/// Wrapper: update statistics and refresh ER caches for affected ranges
fn reduce_grid_statistics_and_refresh_caches<'a>(
    mut state: FittingState<'a>,
    col: usize,
    original_affected_interval: &(usize, usize),
    affected_ranges: &[AffectedRange],
    refinement: &RefinementStrategy,
) -> FittingState<'a> {
    let &(start, end) = original_affected_interval;
    // Convert AffectedRange to point ranges for update_statistics
    // update_statistics expects a Vec indexed by column number, so we need to build
    // a full vector with empty ranges (1, 0) for unaffected columns
    let mut affected_points_range = vec![(1usize, 0usize); state.p];
    for affected_range in affected_ranges {
        affected_points_range[affected_range.col] = affected_range.point_range;
    }
    state = refinement.update_statistics(state, col, start, end, &affected_points_range);
    state = refinement.refresh_error_reduction_caches_for_affected(state, affected_ranges);
    state
}

/// Wrapper: apply constraint filters to affected precomputed caches
fn apply_constraint_filters_for_affected<'a>(
    mut state: FittingState<'a>,
    affected_ranges: &[AffectedRange],
    constraint: &GridConstraint,
    refinement_strategy: &RefinementStrategy,
) -> FittingState<'a> {
    constraint.filter_error_reductions_for_affected(
        &mut state,
        affected_ranges,
        refinement_strategy,
    );
    state
}

fn reduce_loop_state_for_split<'a>(
    mut state: FittingState<'a>,
    split_candidate: &SplitCandidate,
) -> FittingState<'a> {
    state.loop_state.split_count += 1;
    state.loop_state.fineness += 1;
    state.loop_state.consecutive_resplits = 0;
    state.current_error -= split_candidate.error_reduction;
    state
}

fn reduce_loop_state_for_resplit<'a>(
    mut state: FittingState<'a>,
    resplit_candidate: &ResplitCandidate,
) -> FittingState<'a> {
    state.loop_state.resplit_count += 1;
    state.loop_state.consecutive_resplits += 1;
    state.current_error -= resplit_candidate.error_reduction;
    state
}

fn reduce_loop_state_for_merge<'a>(
    mut state: FittingState<'a>,
    merge_candidate: &MergeCandidate,
) -> FittingState<'a> {
    state.loop_state.merge_count += 1;
    state.loop_state.fineness = state.loop_state.fineness.saturating_sub(1);
    state.loop_state.consecutive_resplits = 0;
    state.current_error -= merge_candidate.error_reduction;
    state
}

/// Set the signed axis for constraint tracking
/// For AllPositiveConstraint, this triggers global filtering of all candidates
fn reduce_set_signed_axis<'a>(
    mut state: FittingState<'a>,
    col: usize,
    constraint: &GridConstraint,
    refinement_strategy: &RefinementStrategy,
) -> FittingState<'a> {
    let was_none = state.constraint_state.signed_axis.is_none();
    state.constraint_state.signed_axis = Some(col as u8);

    // For AllPositiveConstraint, filter all candidates globally when signed axis is first set
    if was_none {
        constraint.filter_error_reductions_globally(&mut state, refinement_strategy);
    }

    state
}

/// Terminate the fitting process
fn reduce_terminate(mut state: FittingState<'_>, reason: String) -> FittingState<'_> {
    // For now, just return the state
    // In the future, we could set a termination flag
    // The reason is consumed but not currently used
    log::debug!("Terminating; reason='{}'", reason);
    state.terminated = true;
    state
}

/// Apply multiple actions in sequence
fn reduce_composite<'a>(
    mut state: FittingState<'a>,
    actions: Vec<FittingAction>,
    refinement_strategy: &RefinementStrategy,
    split_strategy: &SplitStrategy,
    constraint: &GridConstraint,
) -> FittingState<'a> {
    for action in actions {
        state = fitting_reducer(
            state,
            action,
            refinement_strategy,
            split_strategy,
            constraint,
        );
    }
    state
}

/// Multiply the model's global scaling by a factor
fn reduce_apply_scaling(mut state: FittingState<'_>, factor: f64) -> FittingState<'_> {
    log::debug!(
        "Applying scaling factor: {} (old scaling: {})",
        factor,
        state.scaling
    );
    state.scaling *= factor;
    state.y_hat *= factor;
    state.residuals = &state.labels - &state.y_hat;
    state
}
