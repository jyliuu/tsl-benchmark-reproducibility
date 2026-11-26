use super::grid::FittedTreeGrid;
pub use fitter::fit_ensemble;
use serde::{Deserialize, Serialize};
pub mod params;

mod align_signs;
mod combine_grids;
mod fitter;
mod projection;
mod reconstruction;
mod reference_grid;
mod tensor_power;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeGridFamily {
    pub tree_grids: Vec<FittedTreeGrid>,
    pub primary_tree_grid: FittedTreeGrid,
    pub candidate_indices: Option<Vec<usize>>,
    pub aggregation_method: Aggregation,
    pub scaling: Option<f64>,
    pub energy: Option<f64>,
}

#[derive(PartialEq, Debug, Clone, Serialize, Deserialize)]
pub enum Aggregation {
    Mean,
    GeometricMean,
    Combined,
}

impl Aggregation {
    fn predict(&self, x: ArrayView2<f64>, tgf: &TreeGridFamily) -> Array1<f64> {
        tgf.scaling.unwrap_or(1.0) * self.predict_unscaled(x, tgf)
    }

    fn predict_unscaled(&self, x: ArrayView2<f64>, tgf: &TreeGridFamily) -> Array1<f64> {
        let n = x.nrows();
        let n_grids = tgf.tree_grids.len();
        match self {
            Self::Mean => {
                let mut preds = Array1::zeros(n);
                for tree_grid in tgf.tree_grids.iter() {
                    preds += &tree_grid.predict(x);
                }
                preds / n_grids as f64
            }
            Self::GeometricMean => {
                let preds: Vec<Array1<f64>> =
                    tgf.tree_grids.iter().map(|tg| tg.predict(x)).collect();
                let mut stacked_preds = Vec::with_capacity(n * n_grids);
                for i in 0..n {
                    for pred in preds.iter() {
                        stacked_preds.push(pred[i]);
                    }
                }

                Array1::from_shape_fn(n, |i| {
                    let slice = &stacked_preds[i * n_grids..(i + 1) * n_grids];
                    combine_grids::geometric_mean_combiner(slice)
                })
            }
            Self::Combined => tgf.primary_tree_grid.predict_unscaled(x),
        }
    }
}

impl TreeGridFamily {
    pub fn get_tree_grids(&self) -> &Vec<FittedTreeGrid> {
        &self.tree_grids
    }

    pub fn get_primary_tree_grid(&self) -> &FittedTreeGrid {
        &self.primary_tree_grid
    }

    pub fn get_candidate_indices(&self) -> Option<&[usize]> {
        self.candidate_indices.as_deref()
    }

    pub fn new_exact(tree_grids: Vec<FittedTreeGrid>, aggregation_method: Aggregation) -> Self {
        let primary_tree_grid = tree_grids[0].clone();
        Self {
            tree_grids,
            primary_tree_grid,
            candidate_indices: None,
            aggregation_method,
            scaling: None,
            energy: None,
        }
    }

    pub fn new_ensemble(
        tree_grids: Vec<FittedTreeGrid>,
        primary_tree_grid: FittedTreeGrid,
        candidate_indices: Vec<usize>,
        aggregation_method: Aggregation,
    ) -> Self {
        let scaling = if aggregation_method == Aggregation::Combined {
            // Move the scaling from the primary tree grid to the family
            // Maybe primary tree grid scaling should be set to 0?
            let primary_tree_grid_scaling = primary_tree_grid.scaling;
            Some(primary_tree_grid_scaling)
        } else {
            None
        };
        Self {
            tree_grids,
            primary_tree_grid,
            candidate_indices: Some(candidate_indices),
            aggregation_method,
            scaling,
            energy: None,
        }
    }

    pub fn predict_unscaled(&self, x: ArrayView2<f64>) -> Array1<f64> {
        self.aggregation_method.predict_unscaled(x, self)
    }
}

use crate::FittedModel;
use ndarray::{Array1, ArrayView2};

impl FittedModel for TreeGridFamily {
    fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        self.aggregation_method.predict(x, self)
    }
}
