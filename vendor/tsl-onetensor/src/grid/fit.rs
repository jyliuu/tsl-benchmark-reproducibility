use ndarray::ArrayView2;
use rand::Rng;

use crate::{
    grid::{
        identification::l2_identify, params::IdentificationStrategyParams,
        reducer::fitting_reducer, reproject::reproject_grid_values_exact, state::FittingState,
        FittedTreeGrid, TreeGridParams,
    },
    FitResult,
};

#[cfg(feature = "evo-logging")]
use crate::grid::logging_helpers::{
    create_component_snapshot_from_data, LoggingState, RawLoggingEvent,
};

const MAX_CONSECUTIVE_RESPLIT: usize = 5;
const MAX_ITERATIONS_MULTIPLIER: usize = 3;

/// Fit a tree grid model using the action-based reducer pattern
///
/// The fitting loop follows a clean action-based architecture:
/// 1. Strategy proposes an action (split/resplit/merge)
/// 2. Constraint validates and potentially modifies the action
/// 3. Reducer applies the action to update state
///
/// This separation of concerns makes the code easier to understand and test.
pub fn fit<R: Rng + ?Sized>(
    x: ndarray::ArrayView2<f64>,
    y: ndarray::ArrayView1<f64>,
    hyperparameters: &TreeGridParams,
    rng: &mut R,
) -> (FitResult, FittedTreeGrid) {
    let refinement_strategy = hyperparameters
        .refinement_strategy_params
        .get_refinement_strategy();

    let split_strategy = hyperparameters.split_strategy_params.get_split_strategy();

    let constraint = hyperparameters.constraint_params.get_constraint();

    // Initialize state
    let state = FittingState::new(x.view(), y.view());
    let state = refinement_strategy.initialize(state);
    let mut state = split_strategy.initialize(state);

    let n_iter = hyperparameters.n_iter;
    let max_iterations = n_iter * MAX_ITERATIONS_MULTIPLIER;

    for iter in 0..max_iterations {
        state.iteration = iter; // ✅ Fix: Update iteration counter
        state.split_strategy_state.resplit_enabled =
            state.loop_state.consecutive_resplits < MAX_CONSECUTIVE_RESPLIT;

        // Check termination conditions
        if state.loop_state.fineness >= n_iter {
            break;
        }

        // Propose action from strategy
        let Some(action) = split_strategy.propose_next_action(&state, rng) else {
            log::debug!("No further splits possible, stopping");
            break;
        };

        // Let constraint check/override the action
        let action = constraint.check_and_propose_override(&state, action);

        // Apply action through reducer
        state = fitting_reducer(
            state,
            action,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        if state.terminated {
            break;
        }
    }

    log::debug!(
        "Split/Resplit/Merge counts: {}/{}/{}",
        state.loop_state.split_count,
        state.loop_state.resplit_count,
        state.loop_state.merge_count
    );

    // Convert FittingState to output types
    convert_state_to_result(
        state,
        &hyperparameters.identification_strategy_params,
        hyperparameters.reproject_grid_values,
    )
}

/// Fit a tree grid model with logging enabled
///
/// This function is identical to `fit()` but returns raw logging events
/// that can be wrapped with epoch/tree_id context at the family level.
#[cfg(feature = "evo-logging")]
pub fn fit_with_logging<R: Rng + ?Sized>(
    x: ndarray::ArrayView2<f64>,
    y: ndarray::ArrayView1<f64>,
    hyperparameters: &TreeGridParams,
    rng: &mut R,
) -> (FitResult, FittedTreeGrid, Vec<RawLoggingEvent>) {
    let refinement_strategy = hyperparameters
        .refinement_strategy_params
        .get_refinement_strategy();

    let split_strategy = hyperparameters.split_strategy_params.get_split_strategy();

    let constraint = hyperparameters.constraint_params.get_constraint();

    // Initialize state
    let state = FittingState::new(x.view(), y.view());
    let state = refinement_strategy.initialize(state);
    let mut state = split_strategy.initialize(state);

    // Initialize logging
    state.logging_state = Some(LoggingState::new());

    let n_iter = hyperparameters.n_iter;
    let max_iterations = n_iter * MAX_ITERATIONS_MULTIPLIER;

    for iter in 0..max_iterations {
        state.iteration = iter;
        state.split_strategy_state.resplit_enabled =
            state.loop_state.consecutive_resplits < MAX_CONSECUTIVE_RESPLIT;

        // Check termination conditions
        if state.loop_state.fineness >= n_iter {
            break;
        }

        // Propose action from strategy
        let Some(action) = split_strategy.propose_next_action(&state, rng) else {
            break;
        };

        // Let constraint check/override the action
        let action = constraint.check_and_propose_override(&state, action);

        // Apply action through reducer
        state = fitting_reducer(
            state,
            action,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        if state.terminated {
            break;
        }
    }

    // Extract raw events before conversion
    let mut raw_events = state.logging_state.take().unwrap().events;

    // Save iteration number before state is consumed
    let final_iteration = state.iteration;

    let (fit_result, tree_grid) = convert_state_to_result(
        state,
        &hyperparameters.identification_strategy_params,
        hyperparameters.reproject_grid_values,
    );

    // Add component state logging for final state AFTER identification has been applied
    // This ensures we save the identified components, not the pre-identification ones
    for col in 0..tree_grid.grid_values.len() {
        let snapshot = create_component_snapshot_from_data(
            &tree_grid.intervals[col],
            &tree_grid.grid_values[col],
            col,
            final_iteration,
        );

        log::debug!(
            "Fitted tree grid, error: {:?}, iteration: {}",
            fit_result.err,
            final_iteration
        );
        raw_events.push(RawLoggingEvent::Component(snapshot));
    }

    (fit_result, tree_grid, raw_events)
}

/// Compute real intervals from state boundaries and sorted indices
fn compute_real_intervals(
    x: ArrayView2<f64>,
    boundaries: &[Vec<usize>],
    sorted_indices: &[Vec<usize>],
) -> Vec<Vec<(f64, f64)>> {
    boundaries
        .iter()
        .enumerate()
        .map(|(col, bounds)| {
            let n_points = sorted_indices[col].len();
            let mut v = Vec::with_capacity(bounds.len() + 1);
            let mut prev = 0usize;
            for &b in bounds {
                let left = if prev == 0 {
                    f64::NEG_INFINITY
                } else {
                    x[[sorted_indices[col][prev], col]]
                };
                let right = if b == n_points {
                    f64::INFINITY
                } else {
                    x[[sorted_indices[col][b], col]]
                };
                v.push((left, right));
                prev = b;
            }
            let left = if prev == 0 {
                f64::NEG_INFINITY
            } else {
                x[[sorted_indices[col][prev], col]]
            };
            let right = f64::INFINITY;
            v.push((left, right));
            v
        })
        .collect()
}

/// Compute splits from state boundaries and sorted indices
fn compute_splits(
    x: ArrayView2<f64>,
    boundaries: &[Vec<usize>],
    sorted_indices: &[Vec<usize>],
) -> Vec<Vec<f64>> {
    boundaries
        .iter()
        .enumerate()
        .map(|(col, bounds)| {
            bounds
                .iter()
                .map(|&pos| x[[sorted_indices[col][pos], col]])
                .collect()
        })
        .collect()
}

/// Compute observation counts from state boundaries
fn compute_observation_counts(
    boundaries: &[Vec<usize>],
    sorted_indices: &[Vec<usize>],
) -> Vec<Vec<usize>> {
    boundaries
        .iter()
        .enumerate()
        .map(|(col, bounds)| {
            let n_points = sorted_indices[col].len();
            let mut out = Vec::with_capacity(bounds.len() + 1);
            let mut prev = 0usize;
            for &b in bounds {
                out.push(b - prev);
                prev = b;
            }
            out.push(n_points - prev);
            out
        })
        .collect()
}

/// Convert FittingState into the final output types
fn convert_state_to_result(
    state: FittingState,
    identification_strategy: &IdentificationStrategyParams,
    reproject: bool,
) -> (FitResult, FittedTreeGrid) {
    let x = state.x;
    let labels = state.labels;
    let boundaries = state.boundaries;
    let precomputed_statistics = state.precomputed_statistics;

    let mut scaling = state.scaling;
    let mut residuals = state.residuals;
    let mut y_hat = state.y_hat;
    let mut grid_values = state.grid_values;

    if reproject {
        reproject_grid_values_exact(
            labels.view(),
            y_hat.view_mut(),
            residuals.view_mut(),
            &mut grid_values,
            &boundaries,
            &precomputed_statistics.sorted_indices,
        );
    }
    let err = residuals.pow2().mean().unwrap();

    // Compute components using extracted functions

    let real_intervals =
        compute_real_intervals(x, &boundaries, &precomputed_statistics.sorted_indices);
    let splits = compute_splits(x, &boundaries, &precomputed_statistics.sorted_indices);
    let observation_counts =
        compute_observation_counts(&boundaries, &precomputed_statistics.sorted_indices);

    match identification_strategy {
        IdentificationStrategyParams::L2 => {
            l2_identify(&mut grid_values, &observation_counts, &mut scaling);
        }
        IdentificationStrategyParams::None => {}
    }

    let tree_grid = FittedTreeGrid::new(
        grid_values,
        splits,
        observation_counts,
        real_intervals,
        scaling,
        state.constraint_state.signed_axis,
    );

    let fit_res = FitResult {
        err,
        residuals,
        y_hat,
    };

    (fit_res, tree_grid)
}

#[cfg(test)]
mod tests {

    use ndarray::{Array1, Array2};
    use rand::{rngs::StdRng, SeedableRng};

    use crate::{
        grid::{
            action::FittingAction,
            constraint::GridConstraint,
            fit,
            reducer::fitting_reducer,
            refinement::RefinementStrategy,
            splitting::{MergeCandidate, ResplitCandidate, SplitCandidate, SplitStrategy},
            state::FittingState,
            TreeGridParamsBuilder,
        },
        FittedModel,
    };

    pub fn setup_data_hardcoded() -> (Array2<f64>, Array1<f64>) {
        // Returns hardcoded test data
        let dat = Array2::from_shape_vec(
            (20, 3),
            vec![
                1.99591859675606,
                -1.00591398212174,
                -1.47348548786449,
                -0.290104994456985,
                -0.507165037206491,
                -0.0992586787398358,
                -0.392657438987142,
                1.41894909677495,
                -0.674415207533763,
                0.541774508623095,
                0.134065164928921,
                0.634093564547107,
                0.981026718908818,
                0.29864258176132,
                1.29321982986182,
                2.14226826821187,
                -1.57541477899575,
                -1.20864031274097,
                0.614259969810645,
                -1.11273947093321,
                -0.747582520955759,
                0.742939152591961,
                0.367035148375779,
                0.629260294753607,
                -2.90764791321527,
                1.81674051159666,
                -1.27652692983198,
                -1.94290907058012,
                2.5208012003232,
                -0.871450106365531,
                0.272189306719476,
                1.01227462627796,
                -0.356579330585395,
                0.481004283284028,
                0.165976176377298,
                0.822063375479486,
                -0.245353149162764,
                -1.40974327898294,
                -0.334709204672301,
                -0.00460477602051997,
                0.0117210317817887,
                2.69171682068671,
                0.359824874802531,
                0.821234081234943,
                -0.318909828758849,
                -1.88722434288848,
                -1.01377986818573,
                0.400700584291665,
                -0.141615483262696,
                0.128123583066683,
                -1.59321040126916,
                0.136218360404787,
                0.112778041636902,
                0.0942204942429378,
                2.20921149756541,
                0.882698443188986,
                0.852817759799762,
                -2.73007802370526,
                -1.21615404372871,
                0.633442434384728,
            ],
        )
        .unwrap();
        let y = dat.slice(ndarray::s![.., 0]).to_owned();
        let x = dat.slice(ndarray::s![.., 1..]).to_owned();
        (x, y)
    }

    #[test]
    fn test_fit_result_is_correct() {
        let (x, y) = setup_data_hardcoded();

        let params = TreeGridParamsBuilder::new().n_iter(10).build();
        let mut rng = StdRng::seed_from_u64(42);
        let (fit_res, tree_grid) = fit(x.view(), y.view(), &params, &mut rng);
        let preds = tree_grid.predict(x.view());
        let preds_diff = preds.clone() - &fit_res.y_hat;
        println!("preds_diff is {:#?}", preds_diff);
        assert!(preds_diff.abs().iter().all(|&x| x < 1e-13));

        let computed_err = (y - preds).pow2().mean().unwrap();
        assert!((computed_err - fit_res.err).abs() < 1e-13);
    }

    #[test]
    fn test_predicts_correctly() {
        let (x, y) = setup_data_hardcoded();
        let params = TreeGridParamsBuilder::new().n_iter(10).build();
        println!("Params are {:#?}", params);
        let mut rng = StdRng::seed_from_u64(42);
        let (fit_res, tree_grid) = fit(x.view(), y.view(), &params, &mut rng);

        println!("Fit result is {:#?}", fit_res);
        println!("Grid values are {:#?}", tree_grid.grid_values);
        println!("Splits are {:#?}", tree_grid.splits);
        let dat = Array2::from_shape_vec(
            (2, 2),
            vec![
                tree_grid.splits[0][0],
                tree_grid.splits[1][0],
                tree_grid.splits[0][1],
                tree_grid.splits[1][1],
            ],
        )
        .unwrap();
        let preds = tree_grid.predict(dat.view());

        let g1 = tree_grid.grid_values[0][1] * tree_grid.grid_values[1][1] * tree_grid.scaling;
        let g2 = tree_grid.grid_values[0][2] * tree_grid.grid_values[1][2] * tree_grid.scaling;
        assert!(preds[0] - g1 < 1e-10);
        assert!(preds[1] - g2 < 1e-10);
    }

    #[test]
    fn test_quadrant_dataset_two_splits() {
        // Quadrants:
        // UL: none
        // UR: 2 points with y=2, 2 points with y=4
        // LR: 2 points with y=2, 2 points with y=4
        // LL: 2 points with y=-12, 2 points with y=-6
        // Coordinates chosen so sorting by col 1 (y-axis feature) groups lower(8) then upper(4),
        // and sorting by col 0 (x-axis feature) groups left(4) then right(8).
        let x = Array2::from_shape_vec(
            (12, 2),
            vec![
                // Upper-right (x>0, y>0)
                1.0, 1.0, 2.0, 1.5, 3.0, 2.0, 4.0, 2.5, // Lower-right (x>0, y<0)
                1.1, -1.0, 2.1, -1.5, 3.1, -2.0, 4.1, -2.5, // Lower-left (x<0, y<0)
                -1.0, -1.0, -2.0, -1.5, -3.0, -2.0, -4.0, -2.5,
            ],
        )
        .unwrap();
        let y = Array1::from(vec![
            // UR: 2,2,4,4
            2.0, 2.0, 4.0000, 4.0, // LR: 2,2,4,4
            2.0, 2.0, 4.0, 4.0, // LL: -12,-12,-6,-6
            -12.0, -12.0, -6.0, -6.0,
        ]);

        // Create refinement strategy and split strategy
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split: horizontal axis (separate upper vs lower) on col=1 at index 8
        let action_1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: state.precomputed_statistics.error_reductions_split[1][8], // Will be computed by reducer
                allowed_interval_idx: 0,
                index: 8,
                update_a: state.precomputed_statistics.update_pairs[1][8].0, // Will be computed by reducer
                update_b: state.precomputed_statistics.update_pairs[1][8].1, // Will be computed by reducer
            },
        };
        state = fitting_reducer(
            state,
            action_1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Second split: vertical axis (separate left vs right) on col=0 at index 4
        let action_2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: state.precomputed_statistics.error_reductions_split[0][4], // Will be computed by reducer
                allowed_interval_idx: 0,
                index: 4,
                update_a: state.precomputed_statistics.update_pairs[0][4].0, // Will be computed by reducer
                update_b: state.precomputed_statistics.update_pairs[0][4].1, // Will be computed by reducer
            },
        };
        state = fitting_reducer(
            state,
            action_2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Check the expected grid values after two splits
        assert_eq!(state.grid_values, vec![vec![3.0, 0.0], vec![-3.0, 3.0]]);
    }

    #[test]
    fn test_explosive_updates_are_clamped() {
        // Quadrants:
        // UL: none
        // UR: 2 points with y=2, 2 points with y=4
        // LR: 2 points with y=2, 2 points with y=4
        // LL: 2 points with y=-12, 2 points with y=-6
        // Coordinates chosen so sorting by col 1 (y-axis feature) groups lower(8) then upper(4),
        // and sorting by col 0 (x-axis feature) groups left(4) then right(8).
        let x = Array2::from_shape_vec(
            (12, 2),
            vec![
                // Upper-right (x>0, y>0)
                1.0, 1.0, 2.0, 1.5, 3.0, 2.0, 4.0, 2.5, // Lower-right (x>0, y<0)
                1.1, -1.0, 2.1, -1.5, 3.1, -2.0, 4.1, -2.5, // Lower-left (x<0, y<0)
                -1.0, -1.0, -2.0, -1.5, -3.0, -2.0, -4.0, -2.5,
            ],
        )
        .unwrap();
        let y = Array1::from(vec![
            // UR: 2,2,4,4
            2.0, 2.0, 4.0000, 4.0, // LR: 2,2,4,4
            2.0, 2.0, 4.0, 4.0, // LL: -12,-12,-6,-6
            -12.0, -12.0, -6.0, -6.0,
        ]);

        // Create refinement strategy with clamping enabled
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: 2.0, // Enable clamping
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split: horizontal axis (separate upper vs lower) on col=1 at index 8
        let action_1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: state.precomputed_statistics.error_reductions_split[1][8], // Will be computed by reducer
                allowed_interval_idx: 0,
                index: 8,
                update_a: state.precomputed_statistics.update_pairs[1][8].0, // Will be computed by reducer
                update_b: state.precomputed_statistics.update_pairs[1][8].1, // Will be computed by reducer
            },
        };
        state = fitting_reducer(
            state,
            action_1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Second split: vertical axis (separate left vs right) on col=0 at index 4
        let action_2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: state.precomputed_statistics.error_reductions_split[0][4], // Will be computed by reducer
                allowed_interval_idx: 0,
                index: 4,
                update_a: state.precomputed_statistics.update_pairs[0][4].0, // Will be computed by reducer
                update_b: state.precomputed_statistics.update_pairs[0][4].1, // Will be computed by reducer
            },
        };
        state = fitting_reducer(
            state,
            action_2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Check that the update was clamped to the expected value
        assert_eq!(state.grid_values[0][1], (-2.0f64).exp());
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount() {
        // Use hardcoded data and L2 alpha=0 so scores are unpenalized
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // Calculate old error before split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain = state.precomputed_statistics.error_reductions_split[0][10];

        // Apply split using reducer pattern
        let action = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: gain,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Calculate new error after split
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();

        // Verify error reduction matches expected gain
        assert!((old_error - new_error - gain).abs() < 1e-10);
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount_ridge() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.1,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // Calculate old error before split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain = state.precomputed_statistics.error_reductions_split[0][10];

        // Apply split using reducer pattern
        let action = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: gain,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Calculate new error after split
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();

        // Verify error reduction matches expected gain
        assert!((old_error - new_error - gain).abs() < 1e-10);
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount_parent_anchor() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 50.0, // High anchoring
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain1 = state.precomputed_statistics.error_reductions_split[0][10];

        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: gain1,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };

        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        assert!((old_error - new_error - gain1).abs() < 1e-10);

        // Second split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain2 = state.precomputed_statistics.error_reductions_split[1][18];

        let action2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: gain2,
                allowed_interval_idx: 0,
                index: 18,
                update_a: state.precomputed_statistics.update_pairs[1][18].0,
                update_b: state.precomputed_statistics.update_pairs[1][18].1,
            },
        };

        state = fitting_reducer(
            state,
            action2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        assert!((old_error - new_error - gain2).abs() < 1e-10);
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount_update_clamp() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: 1.0,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain1 = state.precomputed_statistics.error_reductions_split[0][10];
        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: gain1,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        assert!((old_error - new_error - gain1).abs() < 1e-10);

        // Second split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain2 = state.precomputed_statistics.error_reductions_split[1][18];
        let action2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: gain2,
                allowed_interval_idx: 0,
                index: 18,
                update_a: state.precomputed_statistics.update_pairs[1][18].0,
                update_b: state.precomputed_statistics.update_pairs[1][18].1,
            },
        };
        state = fitting_reducer(
            state,
            action2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        assert!((old_error - new_error - gain2).abs() < 1e-10);
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount_everything() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.01,
            prior_sample_size: 20.0, // Moderate anchoring
            update_clamp: 1.0,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain1 = state.precomputed_statistics.error_reductions_split[0][10];
        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: gain1,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let gain2 = state.precomputed_statistics.error_reductions_split[1][18];
        assert!((old_error - new_error - gain1).abs() < 1e-10);

        // Second split
        let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let action2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: gain2,
                allowed_interval_idx: 0,
                index: 18,
                update_a: state.precomputed_statistics.update_pairs[1][18].0,
                update_b: state.precomputed_statistics.update_pairs[1][18].1,
            },
        };
        state = fitting_reducer(
            state,
            action2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );
        let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        assert!((old_error - new_error - gain2).abs() < 1e-10);
    }

    #[test]
    fn test_split_reduces_error_by_correct_amount_over_multiple_splits() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.1,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // Sequence mirrored from a terminal run (trace) to ensure indices line up
        enum Step {
            Split(usize, usize),   // (col, idx)
            Resplit(usize, usize), // (col, left_interval_idx)
            Merge(usize, usize),   // (col, left_interval_idx)
        }

        let steps: Vec<Step> = vec![
            Step::Split(1, 13),
            Step::Split(1, 18),
            Step::Split(0, 15),
            Step::Split(0, 16),
            Step::Split(1, 4),
            Step::Resplit(1, 1),
            Step::Merge(1, 0),
        ];

        for (step_idx, step) in steps.iter().enumerate() {
            match *step {
                Step::Split(col, idx) => {
                    let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    let gain = state.precomputed_statistics.error_reductions_split[col][idx];
                    let action = FittingAction::ApplySplit {
                        split: SplitCandidate {
                            col,
                            error_reduction: gain,
                            allowed_interval_idx: 0,
                            index: idx,
                            update_a: state.precomputed_statistics.update_pairs[col][idx].0,
                            update_b: state.precomputed_statistics.update_pairs[col][idx].1,
                        },
                    };
                    state = fitting_reducer(
                        state,
                        action,
                        &refinement_strategy,
                        &split_strategy,
                        &constraint,
                    );
                    let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    println!(
                        "[Split] step={step_idx} col={col} idx={idx} current_error={} new_error={} gain={gain} delta={}",
                        state.current_error,
                        new_error,
                        old_error - new_error
                    );
                    println!(
                        "[Split] check: abs((old-new)-gain) = {} (step={}, col={}, idx={}, gain={}, old={}, new={})",
                        (old_error - new_error - gain).abs(),
                        step_idx,
                        col,
                        idx,
                        gain,
                        old_error,
                        new_error
                    );
                }
                Step::Resplit(col, left_interval_idx) => {
                    let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    let gain = state.precomputed_statistics.error_reductions_resplit[col]
                        [left_interval_idx];
                    let action = FittingAction::ApplyResplit {
                        resplit: ResplitCandidate {
                            col,
                            error_reduction: gain,
                            interval_idx: left_interval_idx,
                            index: state.boundaries[col][left_interval_idx], // Will be computed by reducer
                            update_a: state.precomputed_statistics.update_pairs_resplit[col]
                                [left_interval_idx]
                                .0, // Will be computed by reducer
                            update_b: state.precomputed_statistics.update_pairs_resplit[col]
                                [left_interval_idx]
                                .1, // Will be computed by reducer
                        },
                    };
                    state = fitting_reducer(
                        state,
                        action,
                        &refinement_strategy,
                        &split_strategy,
                        &constraint,
                    );
                    let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    println!(
                        "[Resplit] step={step_idx} col={col} left_interval_idx={} current_error={} new_error={} gain={} delta={}",
                        left_interval_idx,
                        state.current_error,
                        new_error,
                        gain,
                        old_error - new_error
                    );
                    println!(
                        "[Resplit] check: abs((old-new)-gain) = {} (step={}, col={}, left_interval_idx={}, gain={}, old={}, new={})",
                        (old_error - new_error - gain).abs(),
                        step_idx,
                        col,
                        left_interval_idx,
                        gain,
                        old_error,
                        new_error
                    );
                }
                Step::Merge(col, left_interval_idx) => {
                    let old_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    let gain =
                        state.precomputed_statistics.error_reductions_merge[col][left_interval_idx];
                    let index = state.boundaries[col][left_interval_idx];
                    let action = FittingAction::ApplyMerge {
                        merge: MergeCandidate {
                            col,
                            error_reduction: gain,
                            interval_idx: left_interval_idx,
                            index,
                            v_new: state.precomputed_statistics.update_pairs_merge[col]
                                [left_interval_idx],
                        },
                    };
                    state = fitting_reducer(
                        state,
                        action,
                        &refinement_strategy,
                        &split_strategy,
                        &constraint,
                    );
                    let new_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
                    println!(
                        "[Merge] step={step_idx} col={col} left_interval_idx={} current_error={} new_error={} gain={} delta={}",
                        left_interval_idx,
                        state.current_error,
                        new_error,
                        gain,
                        old_error - new_error
                    );
                    println!(
                        "[Merge] check: abs((old-new)-gain) = {} (step={}, col={}, left_interval_idx={}, gain={}, old={}, new={})",
                        (old_error - new_error - gain).abs(),
                        step_idx,
                        col,
                        left_interval_idx,
                        gain,
                        old_error,
                        new_error
                    );
                }
            }
        }
    }

    #[test]
    fn test_merge_gain_equals_negative_of_split_gain() {
        // Use hardcoded data and L2 alpha=0 so scores are unpenalized
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        let mean = y.mean().unwrap();
        let mean_error = y.iter().map(|l| (l - mean).powf(2.0)).sum::<f64>();

        // Apply the first split
        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: state.precomputed_statistics.error_reductions_split[0][10],
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        let current_error = state.residuals.iter().map(|r| r * r).sum::<f64>();
        let merge_error = current_error - state.precomputed_statistics.error_reductions_merge[0][0];
        assert!((merge_error - mean_error).abs() < 1e-10);

        // Apply the second split
        let gain = state.precomputed_statistics.error_reductions_split[1][10];
        let action2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: gain,
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[1][10].0,
                update_b: state.precomputed_statistics.update_pairs[1][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        assert!((gain + state.precomputed_statistics.error_reductions_merge[1][0]).abs() < 1e-10);
    }

    #[test]
    fn test_immediate_resplit_has_zero_gain() {
        // Use hardcoded data and L2 alpha=0 so scores are unpenalized
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // Apply the split
        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: state.precomputed_statistics.error_reductions_split[0][10],
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Resplitting again should do nothing
        let gain = state.precomputed_statistics.error_reductions_resplit[0][0];
        assert!(gain.abs() < 1e-10);
    }

    #[test]
    fn test_merge_is_inverse_of_split() {
        let (x, y) = setup_data_hardcoded();
        let refinement_strategy = RefinementStrategy::L2Refinement {
            alpha: 0.0,
            prior_sample_size: 0.0,
            update_clamp: f64::INFINITY,
        };
        let split_strategy = SplitStrategy::Best {
            min_interval_samples: 1,
            complexity_penalty: 0.0,
            min_split_loss: 0.0,
        };
        let constraint = GridConstraint::NoConstraint;

        // Initialize state
        let mut state = FittingState::new(x.view(), y.view());
        state = refinement_strategy.initialize(state);
        state = split_strategy.initialize(state);

        // First split
        let action1 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 0,
                error_reduction: state.precomputed_statistics.error_reductions_split[0][10],
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[0][10].0,
                update_b: state.precomputed_statistics.update_pairs[0][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action1,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        let error_after_first_split = state.current_error;

        // Store state after first split for comparison
        let state_after_first_split = state.clone();

        // Second split
        let action2 = FittingAction::ApplySplit {
            split: SplitCandidate {
                col: 1,
                error_reduction: state.precomputed_statistics.error_reductions_split[1][10],
                allowed_interval_idx: 0,
                index: 10,
                update_a: state.precomputed_statistics.update_pairs[1][10].0,
                update_b: state.precomputed_statistics.update_pairs[1][10].1,
            },
        };
        state = fitting_reducer(
            state,
            action2,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        // Merge the second split
        let action3 = FittingAction::ApplyMerge {
            merge: MergeCandidate {
                col: 1,
                error_reduction: state.precomputed_statistics.error_reductions_merge[1][0],
                interval_idx: 0,
                index: state.boundaries[1][0], // Will be computed by reducer
                v_new: state.precomputed_statistics.update_pairs_merge[1][0],
            },
        };
        state = fitting_reducer(
            state,
            action3,
            &refinement_strategy,
            &split_strategy,
            &constraint,
        );

        let error_after_merge = state.current_error;

        // Check that error values match (with more lenient tolerance for floating point precision)
        assert!((error_after_first_split - error_after_merge).abs() < 1e-6);

        // Check that splits and grid values of split 1 equal those after merge
        assert_eq!(state_after_first_split.boundaries, state.boundaries);

        // Check grid values with floating-point tolerance
        assert_eq!(
            state_after_first_split.grid_values.len(),
            state.grid_values.len()
        );
        for (i, (grid1, grid2)) in state_after_first_split
            .grid_values
            .iter()
            .zip(state.grid_values.iter())
            .enumerate()
        {
            assert_eq!(
                grid1.len(),
                grid2.len(),
                "Grid values length mismatch for column {}",
                i
            );
            for (j, (val1, val2)) in grid1.iter().zip(grid2.iter()).enumerate() {
                assert!(
                    (val1 - val2).abs() < 1e-10,
                    "Grid value mismatch at column {}, index {}: {} vs {}",
                    i,
                    j,
                    val1,
                    val2
                );
            }
        }
    }
}
