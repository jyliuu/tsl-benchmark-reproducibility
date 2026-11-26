use crate::logging::{self, init_logging};

#[cfg(feature = "evo-logging")]
use crate::logging::{create_logger, LoggingConfig};
use crate::FitResult;
use ndarray::prelude::*;
use rand::{rngs::StdRng, SeedableRng};

use super::{params::TSLOneTensorBoostedParams, TSLOneTensor};
use crate::family::fit_ensemble;
use crate::family::params::ScalingStrategy;
use ndarray_linalg::LeastSquaresSvd;

type Logger = Option<std::rc::Rc<std::cell::RefCell<Box<dyn crate::logging::EvoLogger>>>>;

/// Set up logging if visualdb_path is specified
fn setup_logger(
    db_path: Option<&String>,
    hyperparameters: &TSLOneTensorBoostedParams,
    n_rows: usize,
    n_cols: usize,
) -> Logger {
    let mut logger: Logger = None;
    if let Some(db_path) = db_path {
        #[cfg(feature = "evo-logging")]
        {
            log::info!("Will save split events to database: {}", db_path);
            let config = LoggingConfig {
                db_path: db_path.clone(),
                run_label: None,
                record_residual_updates: false,
                pack_updates_as_blob: false,
                record_error_reduction_summaries: true,
            };
            let boxed = create_logger(Some(config));
            logger = Some(std::rc::Rc::new(std::cell::RefCell::new(boxed)));

            // Start the run
            let params_json = serde_json::to_string(hyperparameters).unwrap();
            if let Some(ref logger_rc) = logger {
                logger_rc
                    .borrow_mut()
                    .start_run(&params_json, n_rows, n_cols);
            }
        }

        #[cfg(not(feature = "evo-logging"))]
        {
            log::warn!(
                "visualdb parameter specified but evo-logging feature is not enabled. Split events will not be saved to database: {}",
                db_path
            );
        }
    }
    logger
}

/// Fit an ensemble with logging wrapper if logger is available
fn fit_ensemble_with_logging<R: rand::Rng + ?Sized>(
    x: ndarray::ArrayView2<f64>,
    y: ndarray::ArrayView1<f64>,
    tgf_params: &crate::family::params::TreeGridFamilyParams,
    rng: &mut R,
    logger: &Logger,
    epoch: usize,
) -> (FitResult, crate::family::TreeGridFamily) {
    #[cfg(feature = "evo-logging")]
    if let Some(ref logger_rc) = logger {
        // Install a global unified event channel for Rayon threads (unbounded)
        let (tx, rx) = std::sync::mpsc::channel();
        crate::logging::set_event_sender(tx);

        let result =
            crate::logging::with_logger(logger_rc.clone(), || fit_ensemble(x, y, tgf_params, rng));

        // Drain events from workers into the logger on the training thread
        crate::logging::drain_logging_events(&rx, logger_rc, epoch);
        crate::logging::clear_event_sender();
        result
    } else {
        fit_ensemble(x, y, tgf_params, rng)
    }

    #[cfg(not(feature = "evo-logging"))]
    {
        fit_ensemble(x, y, tgf_params, rng)
    }
}

/// Split residuals into positive and negative components
/// Returns (y_pos, y_neg) where:
/// - y_pos[i] = max(0, y[i]) - captures under-prediction (positive residuals)
/// - y_neg[i] = max(0, -y[i]) - sign-flipped to capture over-prediction (negative residuals)
fn split_residuals(y: &Array1<f64>) -> (Array1<f64>, Array1<f64>) {
    let y_pos = y.mapv(|v| v.max(0.0));
    let y_neg = y.mapv(|v| (-v).max(0.0));
    (y_pos, y_neg)
}

/// Log combined grid snapshot for visualization
#[cfg(feature = "evo-logging")]
fn log_combined_grid_snapshot(
    logger: &Logger,
    tree_grid_family: &crate::family::TreeGridFamily,
    epoch: usize,
) {
    if let Some(ref logger_rc) = logger {
        crate::logging::with_logger(logger_rc.clone(), || {
            use crate::grid::FittedTreeGrid;
            use serde_json::json;
            let primary: &FittedTreeGrid = &tree_grid_family.primary_tree_grid;

            let grid_json = json!({
                "grid_values": primary.grid_values,
                "splits": primary.splits,
                "intervals": primary.intervals,
            })
            .to_string();
            logging::log_combined_grid(logging::CombinedGridSnapshot {
                epoch,
                energy: tree_grid_family.energy,
                scaling: tree_grid_family.scaling,
                grid_json,
            });
        });
    }
}

/// Flush events to database if logging was set up
fn flush_logger(logger: &Logger) {
    #[cfg(feature = "evo-logging")]
    if let Some(ref logger_rc) = logger {
        if let Err(e) = logger_rc.borrow_mut().flush() {
            log::warn!("Failed to flush events to database: {}", e);
        } else {
            log::info!("Successfully saved split events to database");
        }
    }
}

/// Generic training loop for boosted model
fn train_boosted_model<F>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    hyperparameters: &TSLOneTensorBoostedParams,
    mut on_epoch_end: F,
) -> (FitResult, TSLOneTensor)
where
    F: FnMut(usize, &crate::family::TreeGridFamily, &[crate::family::TreeGridFamily], &Logger),
{
    init_logging(&hyperparameters.log_level);
    log::info!(
        "Fitting boosted model with hyperparameters: {:#?}",
        hyperparameters
    );

    // Set up logging if visualdb_path is specified
    let logger = setup_logger(
        hyperparameters.visualdb_path.as_ref(),
        hyperparameters,
        x.nrows(),
        x.ncols(),
    );

    // Validate constraint compatibility with split_residuals
    let mut tgf_params = hyperparameters.tgf_params.clone();
    if hyperparameters.split_residuals {
        match &tgf_params.tg_params.constraint_params {
            crate::grid::params::ConstraintParams::AllPositive => {
                log::info!("split_residuals enabled with AllPositiveConstraint - compatible");
            }
            _ => {
                log::warn!(
                    "split_residuals=true requires AllPositiveConstraint, but constraint is {:?}. \
                     Forcing AllPositiveConstraint.",
                    tgf_params.tg_params.constraint_params
                );
                tgf_params.tg_params.constraint_params =
                    crate::grid::params::ConstraintParams::AllPositive;
            }
        }
    }

    let mut rng = StdRng::seed_from_u64(hyperparameters.seed);
    let mut y_new = y.to_owned();
    let mut tree_grid_families: Vec<crate::family::TreeGridFamily> = Vec::new();
    // Pre-allocate matrix to store unscaled predictions as columns for Orthogonal Greedy
    let n_samples = x.nrows();
    let n_components_per_epoch = if hyperparameters.split_residuals {
        2
    } else {
        1
    };
    let mut predictions_matrix: Option<Array2<f64>> =
        if hyperparameters.scaling_strategy == ScalingStrategy::OrthogonalGreedy {
            Some(Array2::<f64>::zeros((
                n_samples,
                hyperparameters.epochs * n_components_per_epoch,
            )))
        } else {
            None
        };

    for i in 0..hyperparameters.epochs {
        logging::with_epoch(i, || {
            log::info!("Fitting epoch {}", i);
            if i > 0 {
                let current_n_iter = tgf_params.tg_params.n_iter as f64;
                tgf_params.tg_params.n_iter =
                    ((current_n_iter * hyperparameters.decay).round() as usize).max(1);
            }

            if hyperparameters.split_residuals {
                // Split residuals into positive and negative components
                let (y_pos, y_neg) = split_residuals(&y_new);
                log::info!(
                    "Epoch {}: Split residuals - pos count: {}, neg count: {}",
                    i,
                    y_pos.iter().filter(|&&v| v > 0.0).count(),
                    y_neg.iter().filter(|&&v| v > 0.0).count()
                );

                // Fit family for positive residuals
                let (fit_result_pos, mut family_pos) = fit_ensemble_with_logging(
                    x.view(),
                    y_pos.view(),
                    &tgf_params,
                    &mut rng,
                    &logger,
                    i * 2,
                );

                // Fit family for negative residuals
                let (fit_result_neg, mut family_neg) = fit_ensemble_with_logging(
                    x.view(),
                    y_neg.view(),
                    &tgf_params,
                    &mut rng,
                    &logger,
                    i * 2 + 1,
                );

                // Get unscaled predictions from both families
                let preds_pos_unscaled = family_pos.predict_unscaled(x);
                let preds_neg_unscaled = family_neg.predict_unscaled(x);

                // Handle scaling strategies for split residuals
                let (err, residuals) = match hyperparameters.scaling_strategy {
                    ScalingStrategy::PureGreedy => {
                        // Scale positive family
                        let preds_pos_ssq: f64 = preds_pos_unscaled.iter().map(|v| v * v).sum();
                        let preds_pos_scaled = if preds_pos_ssq > 0.0 {
                            let y_ipr_pos = y_pos.dot(&preds_pos_unscaled);
                            let scaling_pos = y_ipr_pos / preds_pos_ssq;
                            family_pos.scaling = Some(scaling_pos);
                            &preds_pos_unscaled * scaling_pos
                        } else {
                            log::warn!("Positive family predictions are constant");
                            preds_pos_unscaled.clone()
                        };

                        // Scale negative family
                        let preds_neg_ssq: f64 = preds_neg_unscaled.iter().map(|v| v * v).sum();
                        let preds_neg_scaled = if preds_neg_ssq > 0.0 {
                            let y_ipr_neg = y_neg.dot(&preds_neg_unscaled);
                            let scaling_neg = y_ipr_neg / preds_neg_ssq;
                            family_neg.scaling = Some(scaling_neg);
                            &preds_neg_unscaled * scaling_neg
                        } else {
                            log::warn!("Negative family predictions are constant");
                            preds_neg_unscaled.clone()
                        };

                        // Combine predictions: subtract because y_neg was sign-flipped
                        let combined_preds = &preds_pos_scaled - &preds_neg_scaled;
                        let residuals = &y_new - &combined_preds;
                        let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                        (err, residuals.to_owned())
                    }
                    ScalingStrategy::OrthogonalGreedy => {
                        let preds_mat = predictions_matrix.as_mut().unwrap();
                        // Store both unscaled predictions
                        let energy_pos = preds_pos_unscaled.pow2().mean().unwrap();
                        let energy_neg = preds_neg_unscaled.pow2().mean().unwrap();
                        family_pos.energy = Some(energy_pos);
                        family_neg.energy = Some(energy_neg);
                        log::info!(
                            "Energy of epoch {} pos: {:?}, neg: {:?}",
                            i,
                            energy_pos,
                            energy_neg
                        );
                        preds_mat.column_mut(i * 2).assign(&preds_pos_unscaled);
                        preds_mat.column_mut(i * 2 + 1).assign(&preds_neg_unscaled);

                        // Slice matrix up to current epoch: columns 0..(2*(i+1))
                        let k = 2 * (i + 1);
                        let x_mat = preds_mat.slice(s![.., 0..k]);

                        // Solve least squares: X w ≈ y
                        if let Ok(result) = x_mat.least_squares(&y) {
                            let w = result.solution;
                            log::info!("New projected weights (split mode): {:?}", w);
                            // Update scalings for all families
                            for (j, prev_tgf) in tree_grid_families.iter_mut().enumerate() {
                                if j < w.len() {
                                    prev_tgf.scaling = Some(w[j]);
                                }
                            }
                            family_pos.scaling = Some(w[k - 2]);
                            family_neg.scaling = Some(w[k - 1]);

                            // Update residuals and error
                            let preds_all = x_mat.dot(&w);
                            let residuals = &y - &preds_all;
                            let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                            (err, residuals.to_owned())
                        } else {
                            log::warn!(
                                "OLS solve failed for OrthogonalGreedy, falling back to greedy"
                            );
                            // Fallback: use unscaled predictions
                            let combined_preds = &preds_pos_unscaled - &preds_neg_unscaled;
                            let residuals = &y_new - &combined_preds;
                            let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                            (err, residuals.to_owned())
                        }
                    }
                    ScalingStrategy::Off => {
                        // No scaling: combine unscaled predictions
                        let combined_preds = &preds_pos_unscaled - &preds_neg_unscaled;
                        let residuals = &y_new - &combined_preds;
                        let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                        (err, residuals.to_owned())
                    }
                };

                y_new = residuals.clone();

                // Store both families BEFORE callback so callback can access them
                tree_grid_families.push(family_pos);
                tree_grid_families.push(family_neg);

                // Log epoch scalings
                if let Some(ref logger_rc) = logger {
                    crate::logging::with_logger(logger_rc.clone(), || {
                        match hyperparameters.scaling_strategy {
                            ScalingStrategy::OrthogonalGreedy => {
                                // Log all scalings that were updated (epochs 0..i)
                                for (j, prev_tgf) in tree_grid_families.iter().enumerate() {
                                    if j < 2 * i {
                                        if let Some(scaling) = prev_tgf.scaling {
                                            logging::log_epoch_scaling(
                                                logging::EpochScalingSnapshot {
                                                    epoch: j,
                                                    scaling,
                                                    optimization_epoch: i, // Re-optimized at epoch i
                                                },
                                            );
                                        }
                                    }
                                }
                                // Log current epoch's scalings (both pos and neg)
                                if let Some(scaling) = tree_grid_families[i * 2].scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i * 2,
                                        scaling,
                                        optimization_epoch: i,
                                    });
                                }
                                if let Some(scaling) = tree_grid_families[i * 2 + 1].scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i * 2 + 1,
                                        scaling,
                                        optimization_epoch: i,
                                    });
                                }
                            }
                            ScalingStrategy::PureGreedy | ScalingStrategy::Off => {
                                // Log only the current epoch's scalings (if available)
                                if let Some(scaling) = tree_grid_families[i * 2].scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i * 2,
                                        scaling,
                                        optimization_epoch: i,
                                    });
                                }
                                if let Some(scaling) = tree_grid_families[i * 2 + 1].scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i * 2 + 1,
                                        scaling,
                                        optimization_epoch: i,
                                    });
                                }
                            }
                        }
                    });
                }

                // Callback for specific logic (test error, etc)
                // Pass positive family as representative
                // For split_residuals, include both current families in prev_families slice for test error computation
                if hyperparameters.split_residuals {
                    on_epoch_end(
                        i,
                        &tree_grid_families[i * 2],
                        &tree_grid_families[..i * 2 + 2],
                        &logger,
                    );
                    // Log both positive and negative families with their correct epoch numbers
                    #[cfg(feature = "evo-logging")]
                    {
                        log_combined_grid_snapshot(&logger, &tree_grid_families[i * 2], i * 2);
                        log_combined_grid_snapshot(
                            &logger,
                            &tree_grid_families[i * 2 + 1],
                            i * 2 + 1,
                        );
                    }
                } else {
                    on_epoch_end(
                        i,
                        &tree_grid_families[i * 2],
                        &tree_grid_families[..i * 2],
                        &logger,
                    );
                }

                log::info!(
                    "Epoch {}, error: {:.6} (pos err: {:.6}, neg err: {:.6})",
                    i,
                    err,
                    fit_result_pos.err,
                    fit_result_neg.err
                );
            } else {
                // Original single-family fitting logic
                let (fit_result, mut tree_grid_family) = fit_ensemble_with_logging(
                    x.view(),
                    y_new.view(),
                    &tgf_params,
                    &mut rng,
                    &logger,
                    i,
                );

                // Handle scaling strategies
                let (err, residuals) = match hyperparameters.scaling_strategy {
                    ScalingStrategy::PureGreedy => {
                        let preds_ssq: f64 = fit_result.y_hat.iter().map(|v| v * v).sum();
                        if preds_ssq > 0.0 {
                            let y_ipr = y_new.dot(&fit_result.y_hat);
                            let scaling = y_ipr / preds_ssq;
                            let y_hat = fit_result.y_hat * scaling;
                            if let Some(existing_scaling) = tree_grid_family.scaling {
                                let updated_scaling = existing_scaling * scaling;
                                tree_grid_family.scaling = Some(updated_scaling);
                            } else {
                                tree_grid_family.scaling = Some(scaling);
                            }
                            // Recompute residuals and error with scaled predictions
                            let residuals = &y_new - &y_hat;
                            let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                            let residuals_owned = residuals.to_owned();
                            (err, residuals_owned)
                        } else {
                            log::error!(
                                "Combined tree grid is singular! Predictions are likely constant, preds: {:?}",
                                fit_result.y_hat
                            );
                            (fit_result.err, fit_result.residuals)
                        }
                    }
                    ScalingStrategy::OrthogonalGreedy => {
                        let preds_mat = predictions_matrix.as_mut().unwrap();
                        // Store current unscaled prediction as column i in the pre-allocated matrix
                        let preds_unscaled = tree_grid_family.predict_unscaled(x);
                        let energy = preds_unscaled.pow2().mean().unwrap();
                        tree_grid_family.energy = Some(energy);
                        log::info!("Energy of epoch {}: {:?}", i, energy);
                        preds_mat.column_mut(i).assign(&preds_unscaled);

                        // Slice matrix up to current epoch: columns 0..(i+1)
                        let k = i + 1;
                        let x_mat = preds_mat.slice(s![.., 0..k]);

                        // Solve least squares: X w ≈ y using SVD (more numerically stable than normal equations)
                        if let Ok(result) = x_mat.least_squares(&y) {
                            let w = result.solution;
                            log::info!("New projected weights: {:?}", w);
                            // Update scalings
                            for (j, prev_tgf) in tree_grid_families.iter_mut().enumerate() {
                                prev_tgf.scaling = Some(w[j]);
                            }
                            tree_grid_family.scaling = Some(w[k - 1]);

                            // Update residuals and error
                            let preds_all = x_mat.dot(&w);
                            let residuals = &y - &preds_all;
                            let err = residuals.mapv(|v| v.powi(2)).mean().unwrap();
                            let residuals_owned = residuals.to_owned();
                            (err, residuals_owned)
                        } else {
                            log::warn!(
                                "OLS solve failed for OrthogonalGreedy, falling back to greedy"
                            );
                            (fit_result.err, fit_result.residuals)
                        }
                    }
                    ScalingStrategy::Off => (fit_result.err, fit_result.residuals),
                };

                // Log epoch scalings
                if let Some(ref logger_rc) = logger {
                    crate::logging::with_logger(logger_rc.clone(), || {
                        match hyperparameters.scaling_strategy {
                            ScalingStrategy::OrthogonalGreedy => {
                                // Log all scalings that were updated (epochs 0..i)
                                for (j, prev_tgf) in tree_grid_families.iter().enumerate() {
                                    if let Some(scaling) = prev_tgf.scaling {
                                        logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                            epoch: j,
                                            scaling,
                                            optimization_epoch: i, // Re-optimized at epoch i
                                        });
                                    }
                                }
                                // Log current epoch's scaling
                                if let Some(scaling) = tree_grid_family.scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i,
                                        scaling,
                                        optimization_epoch: i,
                                    });
                                }
                            }
                            ScalingStrategy::PureGreedy | ScalingStrategy::Off => {
                                // Log only the current epoch's scaling (if available)
                                if let Some(scaling) = tree_grid_family.scaling {
                                    logging::log_epoch_scaling(logging::EpochScalingSnapshot {
                                        epoch: i,
                                        scaling,
                                        optimization_epoch: i, // Computed at epoch i
                                    });
                                }
                            }
                        }
                    });
                }

                y_new = residuals;

                // Callback for specific logic (test error, etc)
                // Pass tree_grid_families so callback can access all previous families with updated scalings
                on_epoch_end(i, &tree_grid_family, &tree_grid_families, &logger);

                log::info!("Epoch {}, error: {:?}", i, err);
                tree_grid_families.push(tree_grid_family);
            }
        });
    }

    let err = y_new.iter().map(|&x| x * x).sum::<f64>() / y_new.len() as f64;
    let fit_result = FitResult {
        err,
        residuals: y_new.clone(),
        y_hat: -y_new + y,
    };

    // Flush events to database if logging was set up
    flush_logger(&logger);

    (fit_result, TSLOneTensor::new(tree_grid_families))
}

pub fn fit_boosted(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    hyperparameters: &TSLOneTensorBoostedParams,
) -> (FitResult, TSLOneTensor) {
    train_boosted_model(
        x,
        y,
        hyperparameters,
        |epoch, tree_grid_family, prev_families, logger| {
            // Log the combined/primary tree grid snapshot for visualization
            // When split_residuals=true, logging is handled in train_boosted_model with correct epoch numbers
            // We can detect split_residuals mode: when split_residuals=true, prev_families includes both
            // current families (pos and neg), so len = 2*(epoch+1). Otherwise len <= epoch+1.
            #[cfg(feature = "evo-logging")]
            {
                let is_split_residuals = prev_families.len() >= 2 * (epoch + 1);
                if !is_split_residuals {
                    log_combined_grid_snapshot(logger, tree_grid_family, epoch);
                }
            }
        },
    )
}

/// Fit a boosted TSLOneTensor model while tracking per-epoch test error on a provided
/// evaluation dataset. The stage-wise predictor at epoch `i` is the sum of
/// predictions from the first `i+1` fitted `TreeGridFamily`s.
pub fn fit_boosted_with_test_error(
    x_train: ArrayView2<f64>,
    y_train: ArrayView1<f64>,
    x_test: ArrayView2<f64>,
    y_test: ArrayView1<f64>,
    hyperparameters: &TSLOneTensorBoostedParams,
) -> (FitResult, TSLOneTensor, Array1<f64>) {
    use crate::FittedModel;

    // Maintain cumulative test predictions of the stage-wise model
    let mut test_errors: Vec<f64> = Vec::with_capacity(hyperparameters.epochs);

    let (fit_res, model) = train_boosted_model(
        x_train,
        y_train,
        hyperparameters,
        |epoch, tree_grid_family, prev_families, logger| {
            // For OrthogonalGreedy, scalings are updated retroactively, so we need to
            // recompute cumulative predictions from scratch using all families with updated scalings
            // prev_families contains families 0..epoch-1 with updated scalings
            // tree_grid_family has the updated scaling for the current epoch

            // Recompute cumulative test predictions from scratch with current scalings
            let mut yhat_test_epoch = Array1::<f64>::zeros(x_test.nrows());
            // Add predictions from all previous families (with updated scalings)
            for family in prev_families {
                yhat_test_epoch += &family.predict(x_test.view());
            }

            // Handle split_residuals mode: need to account for both families from current epoch
            if hyperparameters.split_residuals {
                // In split_residuals mode, we pass prev_families including current epoch families
                // (both positive and negative), so they're already accounted for in the loop above.
                // tree_grid_family is passed for compatibility but not needed here.
            } else {
                // Add prediction from current family (with updated scaling)
                yhat_test_epoch += &tree_grid_family.predict(x_test.view());
            }

            let test_err = (y_test.to_owned() - &yhat_test_epoch)
                .pow2()
                .mean()
                .unwrap();

            // Log test error and combined grid snapshot
            #[cfg(feature = "evo-logging")]
            if let Some(ref logger_rc) = logger {
                crate::logging::with_logger(logger_rc.clone(), || {
                    use crate::logging::{
                        log_grid_error_combined, log_grid_error_fitted, GridErrorVariant,
                    };

                    // Log family-level test error
                    log_grid_error_combined(test_err, GridErrorVariant::Test);
                    // Also log per-tree test error for trees in current family
                    // Note: This computes error if we replaced the current family with just this tree
                    let mut per_tree_test_errs: Vec<f64> = Vec::new();
                    for (tree_id, tg) in tree_grid_family.get_tree_grids().iter().enumerate() {
                        logging::with_tree_id(tree_id, || {
                            // Compute cumulative predictions: all previous families + this tree
                            let mut yhat_test_tree = Array1::<f64>::zeros(x_test.nrows());
                            // Add predictions from all previous families
                            for family in prev_families {
                                yhat_test_tree += &family.predict(x_test.view());
                            }
                            // Replace current family with just this tree
                            yhat_test_tree += &tg.predict(x_test.view());
                            let tree_test_err =
                                (y_test.to_owned() - &yhat_test_tree).pow2().mean().unwrap();
                            per_tree_test_errs.push(tree_test_err);
                            log_grid_error_fitted(tree_test_err, GridErrorVariant::Test);
                        });
                    }
                    if !per_tree_test_errs.is_empty() {
                        let mut min_err = f64::INFINITY;
                        let mut max_err = f64::NEG_INFINITY;
                        let mut sum_err = 0.0;
                        for e in &per_tree_test_errs {
                            if *e < min_err {
                                min_err = *e;
                            }
                            if *e > max_err {
                                max_err = *e;
                            }
                            sum_err += *e;
                        }
                        let mean_err = sum_err / per_tree_test_errs.len() as f64;
                        log::info!(
                            "Epoch {} per-tree test error range: min={:.6}, max={:.6}, mean={:.6} (n={})",
                            epoch, min_err, max_err, mean_err, per_tree_test_errs.len()
                        );
                    }
                });
            }

            log::info!("Epoch {}, test error: {:?}", epoch, test_err);

            // Log the combined/primary tree grid snapshot for visualization
            // When split_residuals=true, logging is handled in train_boosted_model with correct epoch numbers
            // We can detect split_residuals mode: when split_residuals=true, prev_families includes both
            // current families (pos and neg), so len = 2*(epoch+1). Otherwise len <= epoch+1.
            #[cfg(feature = "evo-logging")]
            {
                let is_split_residuals = prev_families.len() >= 2 * (epoch + 1);
                if !is_split_residuals {
                    log_combined_grid_snapshot(logger, tree_grid_family, epoch);
                }
            }

            test_errors.push(test_err);
        },
    );

    (fit_res, model, Array1::from(test_errors))
}
