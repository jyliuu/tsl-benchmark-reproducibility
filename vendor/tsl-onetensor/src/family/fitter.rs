use ndarray::{ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng};
use std::collections::HashMap;

use crate::{
    family::align_signs::align_signs_best_reference,
    grid::{self},
    logging::{self},
    FitResult, FittedModel,
};

use super::super::grid::FittedTreeGrid;
use super::TreeGridFamily;
use super::{
    combine_grids,
    params::{CombinationStrategyParams, TreeGridFamilyParams},
    projection::project_grid_to_vectors,
    reconstruction::reconstruct_grid,
    reference_grid::ReferenceGrid,
    tensor_power::compute_consensus,
};

#[cfg(feature = "use-rayon")]
use rayon::prelude::*;

#[cfg(feature = "evo-logging")]
use crate::grid::{wrap_raw_events_with_context, RawLoggingEvent};
#[cfg(feature = "evo-logging")]
use crate::logging::{current_epoch, log_grid_error_fitted, try_send_event, GridErrorVariant};

/// Fit a single tree grid, handling bagged sampling and logging features
/// Returns (FitResult, FittedTreeGrid, Option<RawLoggingEvent>)
/// The Option is Some when evo-logging is enabled, None otherwise
#[cfg(feature = "evo-logging")]
fn fit_single_tree_grid<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tg_params: &grid::TreeGridParams,
    bagged: bool,
    rng: &mut R,
) -> (FitResult, FittedTreeGrid, Vec<RawLoggingEvent>) {
    if bagged {
        let n = x.nrows();
        let sample_indices: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
        let x_sample = x.select(ndarray::Axis(0), &sample_indices);
        let y_sample = y.select(ndarray::Axis(0), &sample_indices);
        grid::fit_with_logging(x_sample.view(), y_sample.view(), tg_params, rng)
    } else {
        grid::fit_with_logging(x.view(), y.view(), tg_params, rng)
    }
}

#[cfg(not(feature = "evo-logging"))]
fn fit_single_tree_grid<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tg_params: &grid::TreeGridParams,
    bagged: bool,
    rng: &mut R,
) -> (FitResult, FittedTreeGrid) {
    if bagged {
        let n = x.nrows();
        let sample_indices: Vec<usize> = (0..n).map(|_| rng.gen_range(0..n)).collect();
        let x_sample = x.select(ndarray::Axis(0), &sample_indices);
        let y_sample = y.select(ndarray::Axis(0), &sample_indices);
        grid::fit(x_sample.view(), y_sample.view(), tg_params, rng)
    } else {
        grid::fit(x.view(), y.view(), tg_params, rng)
    }
}

/// Process logging events after fitting a tree grid
#[cfg(feature = "evo-logging")]
fn process_logging_events(fit_res: &FitResult, raw_events: Vec<RawLoggingEvent>, tree_id: usize) {
    // Log per-tree training error
    log_grid_error_fitted(fit_res.err, GridErrorVariant::Train);

    // Wrap raw events with context and log them
    let epoch = current_epoch().unwrap_or(0);
    let wrapped_events = wrap_raw_events_with_context(raw_events, epoch, tree_id);
    for event in wrapped_events {
        let _ = try_send_event(event);
    }
}

/// Fit a single tree grid with tree_id context and logging
fn fit_tree_grid_with_context(
    tree_id: usize,
    seed: u64,
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    tg_params: &grid::TreeGridParams,
    bagged: bool,
) -> (FitResult, FittedTreeGrid) {
    logging::with_tree_id(tree_id, || {
        let mut thread_rng = rand::rngs::StdRng::seed_from_u64(seed);

        #[cfg(feature = "evo-logging")]
        let (fit_res, tg, raw_events) =
            fit_single_tree_grid(x, y, tg_params, bagged, &mut thread_rng);

        #[cfg(not(feature = "evo-logging"))]
        let (fit_res, tg) = fit_single_tree_grid(x, y, tg_params, bagged, &mut thread_rng);

        log::debug!("Fitted tree grid, error: {:?}", fit_res.err);

        #[cfg(feature = "evo-logging")]
        process_logging_events(&fit_res, raw_events, tree_id);

        (fit_res, tg)
    })
}

pub fn fit_ensemble<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    hyperparameters: &TreeGridFamilyParams,
    rng: &mut R,
) -> (FitResult, TreeGridFamily) {
    let TreeGridFamilyParams {
        n_trees,
        bagged,
        tg_params,
        combination_strategy,
        similarity_threshold,
        aggregation_method,
    } = hyperparameters;

    // Pre-generate seeds for each thread
    let seeds: Vec<u64> = (0..*n_trees).map(|_| rng.gen()).collect();

    // Fit all tree grids (sequential or parallel based on feature flags)
    #[cfg(not(feature = "use-rayon"))]
    let (_, tree_grids): (Vec<FitResult>, Vec<FittedTreeGrid>) = seeds
        .iter()
        .enumerate()
        .map(|(tree_id, &seed)| fit_tree_grid_with_context(tree_id, seed, x, y, tg_params, *bagged))
        .unzip();

    #[cfg(feature = "use-rayon")]
    let (_, tree_grids): (Vec<FitResult>, Vec<FittedTreeGrid>) = seeds
        .into_par_iter()
        .enumerate()
        .map(|(tree_id, seed)| fit_tree_grid_with_context(tree_id, seed, x, y, tg_params, *bagged))
        .collect();

    // Family-level majority filter by signed_axis
    let mut histogram: HashMap<Option<u8>, usize> = HashMap::new();
    for grid in &tree_grids {
        *histogram.entry(grid.signed_axis).or_insert(0) += 1;
    }
    let majority_status = histogram
        .iter()
        .max_by_key(|(_, count)| *count)
        .map(|(k, _)| *k)
        .unwrap();

    // Filter to survivors
    let tree_grids: Vec<_> = tree_grids
        .into_iter()
        .filter(|g| g.signed_axis == majority_status)
        .collect();

    log::info!(
        "Family majority filter: kept {} grids with signed_axis={:?}",
        tree_grids.len(),
        majority_status
    );

    // Choose combination method based on strategy
    let (candidate_indices, primary_tree_grid) = match combination_strategy {
        CombinationStrategyParams::TensorPower {
            n_bins,
            n_iterations,
        } => {
            // Use Tensor Power Method
            log::info!(
                "Using Tensor Power Method: n_bins={}, n_iterations={}",
                n_bins,
                n_iterations
            );

            // Step 1: Create ReferenceGrid from training data
            let ref_grid = ReferenceGrid::from_data(x.view(), *n_bins);

            // Step 2: Project each bag to vectors
            let mut bagged_components = Vec::new();
            let mut bag_lambdas = Vec::new();

            for grid in &tree_grids {
                let (projected_vectors, new_lambda) = project_grid_to_vectors(grid, &ref_grid);
                bagged_components.push(projected_vectors);
                bag_lambdas.push(new_lambda);
            }

            // Step 3: Compute consensus
            let (consensus_components, consensus_scale) =
                compute_consensus(&bagged_components, &bag_lambdas, *n_iterations);

            // Step 4: Reconstruct grid
            let combined_grid =
                reconstruct_grid(&ref_grid, consensus_components, consensus_scale, x.view());

            // All grids are candidates for tensor power method
            let candidate_indices: Vec<usize> = (0..tree_grids.len()).collect();
            (candidate_indices, combined_grid)
        }
        _ => {
            // Use traditional align_signs + combine_grids approach
            let (_, aligned_signs) = align_signs_best_reference(&tree_grids, *similarity_threshold);
            let combiner_fn = combination_strategy
                .get_combiner_fn()
                .expect("Combiner function should exist for non-TensorPower strategies");
            combine_grids::combine_into_single_tree_grid(
                &tree_grids,
                x.view(),
                aligned_signs,
                combiner_fn,
            )
        }
    };

    let tgf = TreeGridFamily::new_ensemble(
        tree_grids,
        primary_tree_grid,
        candidate_indices,
        aggregation_method.clone(),
    );

    let preds = tgf.predict(x);
    log::debug!("Combined preds mean: {:?}", preds.mean());

    let residuals = &y - &preds;
    let err = residuals.pow2().mean().unwrap();
    log::info!("Combined tree grid error: {:?}", err);
    #[cfg(feature = "evo-logging")]
    {
        use crate::logging::{log_grid_error_combined, GridErrorVariant};
        // Family-level error (epoch-only)
        log_grid_error_combined(err, GridErrorVariant::Train);
    }
    (
        FitResult {
            err,
            residuals: residuals.to_owned(),
            y_hat: preds,
        },
        tgf,
    )
}
