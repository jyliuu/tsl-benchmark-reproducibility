use crate::grid::{action::FittingAction, state::FittingState};
use crate::logging::types::{
    Action, ComponentStateSnapshot, GridError, LoggingMessage, SplitEvent, Update,
};
pub fn create_raw_split_event(
    state: &FittingState,
    action: &FittingAction,
    old_error: f64,
) -> RawLoggingEvent {
    let split_event = create_simple_split_event(state, action, old_error);
    RawLoggingEvent::Split(split_event)
}

fn create_simple_split_event(
    state: &FittingState,
    action: &FittingAction,
    old_error: f64,
) -> SplitEvent {
    let (
        action_type,
        col,
        interval_idx,
        update_a,
        update_b,
        error_reduction,
        split_value,
        left_count,
        right_count,
    ) = match action {
        FittingAction::ApplySplit { split } => {
            // For splits, we need to compute the actual split value and counts
            let col = split.col;
            let split_value = state.x[[
                state.precomputed_statistics.sorted_indices[col][split.index],
                col,
            ]];

            // Find the interval index where the split was applied
            // After split, the split index should be at the boundary position
            let interval_idx = state.boundaries[col]
                .iter()
                .position(|&b| b == split.index)
                .unwrap_or_else(|| {
                    // Fallback: find the interval that contains the split point
                    state.boundaries[col].partition_point(|&b| b <= split.index)
                });

            let (start, _, end) = state.interval_range_left_and_right(col, interval_idx);
            let left_count = split.index.saturating_sub(start);
            let right_count = end.saturating_sub(split.index);

            // Use actual state values after split is applied
            // For splits, the left and right values should be at interval_idx and interval_idx + 1
            let update_a = state.grid_values[col][interval_idx];
            let update_b = if interval_idx + 1 < state.grid_values[col].len() {
                state.grid_values[col][interval_idx + 1]
            } else {
                // This shouldn't happen for splits, but let's be safe
                0.0
            };

            (
                Action::Split,
                split.col,
                interval_idx,
                update_a,
                update_b,
                split.error_reduction,
                Some(split_value),
                Some(left_count),
                Some(right_count),
            )
        }
        FittingAction::ApplyMerge { merge } => {
            // For merges, we need to compute the actual split value and counts
            let col = merge.col;
            let split_value = state.x[[
                state.precomputed_statistics.sorted_indices[col][merge.index],
                col,
            ]];
            let (start, _, end) = state.interval_range_left_and_right(col, merge.interval_idx);
            let left_count = merge.index.saturating_sub(start);
            let right_count = end.saturating_sub(merge.index);

            // Use actual state values after merge is applied
            let update_a = state.grid_values[col][merge.interval_idx];
            let update_b = 0.0; // Dummy value for merge operations

            (
                Action::Merge,
                merge.col,
                merge.interval_idx,
                update_a,
                update_b,
                merge.error_reduction,
                Some(split_value),
                Some(left_count),
                Some(right_count),
            )
        }
        FittingAction::ApplyResplit { resplit } => {
            // For resplits, we need to compute the actual split value and counts
            let col = resplit.col;
            let split_value = state.x[[
                state.precomputed_statistics.sorted_indices[col][resplit.index],
                col,
            ]];
            let (start, _, end) = state.interval_range_left_and_right(col, resplit.interval_idx);
            let left_count = resplit.index.saturating_sub(start);
            let right_count = end.saturating_sub(resplit.index);

            // Use actual state values after resplit is applied
            let update_a = state.grid_values[col][resplit.interval_idx];
            let update_b = if resplit.interval_idx + 1 < state.grid_values[col].len() {
                state.grid_values[col][resplit.interval_idx + 1]
            } else {
                // This shouldn't happen for resplits, but let's be safe
                0.0
            };

            (
                Action::Resplit,
                resplit.col,
                resplit.interval_idx,
                update_a,
                update_b,
                resplit.error_reduction,
                Some(split_value),
                Some(left_count),
                Some(right_count),
            )
        }
        _ => unreachable!(),
    };

    // Compute n_cells_after (total number of cells after the operation)
    let n_cells_after: usize = state
        .grid_values
        .iter()
        .map(|col_values| col_values.len())
        .product();

    // Create residual updates for affected samples
    let mut residual_updates = Vec::new();
    let (start, _, end) = state.interval_range_left_and_right(col, interval_idx);
    for &sample_id in &state.precomputed_statistics.sorted_indices[col][start..end] {
        residual_updates.push(Update {
            sample_id: sample_id as u32,
            residual: state.residuals[sample_id] as f32,
            y_hat: Some(state.y_hat[sample_id] as f32),
        });
    }

    SplitEvent {
        iter_no: state.iteration,
        action: action_type,
        col,
        left_interval_idx: interval_idx,
        split_value,
        update_a: Some(update_a),
        update_b: if action_type == Action::Merge {
            None
        } else {
            Some(update_b)
        },
        left_count,
        right_count,
        gain: Some(error_reduction),
        err_before: Some(old_error),
        err_after: Some(state.current_error),
        n_cells_after,
        residual_updates,
    }
}

/// Internal helper to create component snapshot from intervals and grid values
#[cfg(feature = "evo-logging")]
pub fn create_component_snapshot_from_data(
    intervals: &[(f64, f64)],
    grid_values: &[f64],
    col: usize,
    iter_no: usize,
) -> ComponentStateSnapshot {
    let intervals_count = intervals.len();

    // Handle case where there are no intervals
    if intervals_count == 0 {
        return ComponentStateSnapshot {
            iter_no,
            col,
            intervals_count: 1,
            data: vec![], // Empty data for initial state
        };
    }

    // Build lossless [starts (N), ends (N), values (N)] as f64 and copy to bytes
    // This matches the legacy grid system encoding exactly
    let mut payload: Vec<f64> = Vec::with_capacity(intervals_count * 3);

    // starts - from intervals
    for (start, _) in intervals {
        payload.push(*start);
    }

    // ends - from intervals
    for (_, end) in intervals {
        payload.push(*end);
    }

    // values - the actual grid values
    payload.extend(grid_values.iter().copied());

    // Convert to raw bytes (not JSON!) - matches legacy system
    let data: Vec<u8> = unsafe {
        let len = payload.len() * std::mem::size_of::<f64>();
        let ptr = payload.as_ptr() as *const u8;
        std::slice::from_raw_parts(ptr, len).to_vec()
    };

    ComponentStateSnapshot {
        iter_no,
        col,
        intervals_count,
        data,
    }
}

#[cfg(feature = "evo-logging")]
pub fn create_raw_component_event(
    state: &FittingState,
    col: usize,
    iter_no: usize,
) -> RawLoggingEvent {
    let intervals_count = state.boundaries[col].len() + 1;

    // Handle case where there are no boundaries yet (initial state)
    if state.boundaries[col].is_empty() {
        let snapshot = ComponentStateSnapshot {
            iter_no,
            col,
            intervals_count: 1,
            data: vec![], // Empty data for initial state
        };
        return RawLoggingEvent::Component(snapshot);
    }

    // Compute intervals from state (same logic as in convert_state_to_result)
    let mut intervals = Vec::with_capacity(intervals_count);
    let mut prev = 0usize;
    for &b in &state.boundaries[col] {
        let left = if prev == 0 {
            f64::NEG_INFINITY
        } else {
            state.x[[state.precomputed_statistics.sorted_indices[col][prev], col]]
        };
        let right = if b == state.precomputed_statistics.sorted_indices[col].len() {
            f64::INFINITY
        } else {
            state.x[[state.precomputed_statistics.sorted_indices[col][b], col]]
        };
        intervals.push((left, right));
        prev = b;
    }
    // Add final interval
    let left = if prev == 0 {
        f64::NEG_INFINITY
    } else {
        state.x[[state.precomputed_statistics.sorted_indices[col][prev], col]]
    };
    intervals.push((left, f64::INFINITY));

    let snapshot =
        create_component_snapshot_from_data(&intervals, &state.grid_values[col], col, iter_no);

    RawLoggingEvent::Component(snapshot)
}

/// Helper function to wrap raw events with epoch/tree_id context (called at family level)
///
/// This function converts raw logging events (without epoch/tree_id) into full LoggingMessage
/// events that can be persisted to the SQLite database.
#[cfg(feature = "evo-logging")]
pub fn wrap_raw_events_with_context(
    raw_events: Vec<RawLoggingEvent>,
    epoch: usize,
    tree_id: usize,
) -> Vec<LoggingMessage> {
    raw_events
        .into_iter()
        .map(|raw_event| match raw_event {
            RawLoggingEvent::Split(split_event) => LoggingMessage::Split {
                epoch,
                tree_id,
                event: split_event,
            },
            RawLoggingEvent::Component(snapshot) => LoggingMessage::Component {
                epoch,
                tree_id,
                snapshot,
            },
            RawLoggingEvent::GridError(grid_error) => LoggingMessage::GridErrCombined {
                epoch,
                err: grid_error.err,
                variant: grid_error.variant,
            },
        })
        .collect()
}

// Raw event types without epoch/tree_id - these get wrapped in LoggingMessage at family level
#[derive(Debug, Clone)]
pub enum RawLoggingEvent {
    Split(SplitEvent),
    Component(ComponentStateSnapshot),
    GridError(GridError),
}

// Buffered events collected during fitting
#[derive(Debug, Clone)]
pub struct LoggingState {
    pub events: Vec<RawLoggingEvent>, // Raw events without epoch/tree_id
}

impl Default for LoggingState {
    fn default() -> Self {
        Self::new()
    }
}

impl LoggingState {
    pub fn new() -> Self {
        Self { events: Vec::new() }
    }
}
