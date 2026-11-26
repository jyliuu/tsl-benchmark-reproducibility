use crate::{
    family::Aggregation,
    grid::params::{
        ConstraintParams, IdentificationStrategyParams, RefinementStrategyParams,
        SplitStrategyParams, TreeGridParams, TreeGridParamsBuilder,
    },
};
use serde::Serialize;
// Import the combiner functions
use super::combine_grids::{
    arithmetic_geometric_mean_combiner, arithmetic_mean_combiner, geometric_mean_combiner,
    median_combiner,
};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum CombinationStrategyParams {
    ArithMean,
    Median,
    ArithmeticGeometricMean,
    GeometricMean,
    TensorPower {
        /// Number of quantile bins per axis (default: 256)
        n_bins: usize,
        /// Number of ALS iterations (default: 20)
        n_iterations: usize,
    },
}

type CombinerFn = fn(&[f64]) -> f64;
impl CombinationStrategyParams {
    /// Returns the appropriate combination function pointer, if applicable.
    /// Returns None for TensorPower strategy (which uses a different combination method).
    pub fn get_combiner_fn(&self) -> Option<CombinerFn> {
        match self {
            CombinationStrategyParams::ArithMean => Some(arithmetic_mean_combiner),
            CombinationStrategyParams::Median => Some(median_combiner),
            CombinationStrategyParams::ArithmeticGeometricMean => {
                Some(arithmetic_geometric_mean_combiner)
            }
            CombinationStrategyParams::GeometricMean => Some(geometric_mean_combiner),
            CombinationStrategyParams::TensorPower { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum ScalingStrategy {
    Off,
    PureGreedy,
    OrthogonalGreedy,
}

#[derive(Debug, Clone, Serialize)]
pub struct TreeGridFamilyParams {
    pub n_trees: usize,
    pub bagged: bool,
    pub tg_params: TreeGridParams,
    pub combination_strategy: CombinationStrategyParams,
    pub similarity_threshold: f64,
    pub aggregation_method: Aggregation,
}

// Builder for TreeGridFamilyBoostedParams
#[derive(Debug)]
pub struct TreeGridFamilyParamsBuilder {
    n_trees: usize,
    bagged: bool,
    tg_params_builder: TreeGridParamsBuilder,
    combination_strategy: CombinationStrategyParams,
    similarity_threshold: f64,
    aggregation_method: Aggregation,
}

impl TreeGridFamilyParamsBuilder {
    pub fn new() -> Self {
        Self {
            n_trees: 100,
            bagged: false,
            tg_params_builder: TreeGridParamsBuilder::new(),
            combination_strategy: CombinationStrategyParams::ArithmeticGeometricMean,
            similarity_threshold: 0.0,
            aggregation_method: Aggregation::GeometricMean,
        }
    }

    pub fn aggregation_method(mut self, aggregation_method: Aggregation) -> Self {
        self.aggregation_method = aggregation_method;
        self
    }

    pub fn use_mean_tree_grid_preds(mut self, use_mean_tree_grid_preds: bool) -> Self {
        if use_mean_tree_grid_preds {
            self.aggregation_method = Aggregation::Mean;
        } else {
            self.aggregation_method = Aggregation::Combined;
        }
        self
    }

    pub fn n_trees(mut self, n_trees: usize) -> Self {
        self.n_trees = n_trees;
        self
    }

    pub fn bagged(mut self, bagged: bool) -> Self {
        self.bagged = bagged;
        self
    }

    // Convenience methods for TreeGridParams configuration
    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.tg_params_builder = self.tg_params_builder.n_iter(n_iter);
        self
    }

    pub fn refinement_strategy(mut self, strategy: RefinementStrategyParams) -> Self {
        self.tg_params_builder = self.tg_params_builder.refinement_strategy(strategy);
        self
    }

    pub fn split_strategy(mut self, strategy: SplitStrategyParams) -> Self {
        self.tg_params_builder = self.tg_params_builder.split_strategy(strategy);
        self
    }

    pub fn combination_strategy(mut self, combination_strategy: CombinationStrategyParams) -> Self {
        self.combination_strategy = combination_strategy;
        self
    }

    pub fn constraint(mut self, constraint_params: ConstraintParams) -> Self {
        self.tg_params_builder = self.tg_params_builder.constraint(constraint_params);
        self
    }

    pub fn identification_strategy(
        mut self,
        identification_strategy: IdentificationStrategyParams,
    ) -> Self {
        self.tg_params_builder = self
            .tg_params_builder
            .identification_strategy(identification_strategy);
        self
    }

    pub fn reproject_grid_values(mut self, reproject_grid_values: bool) -> Self {
        self.tg_params_builder = self
            .tg_params_builder
            .reproject_grid_values(reproject_grid_values);
        self
    }

    pub fn similarity_threshold(mut self, similarity_threshold: f64) -> Self {
        self.similarity_threshold = similarity_threshold;
        self
    }

    /// Sets the combination strategy to TensorPower with specified parameters.
    pub fn tensor_power(mut self, n_bins: usize, n_iterations: usize) -> Self {
        self.combination_strategy = CombinationStrategyParams::TensorPower {
            n_bins,
            n_iterations,
        };
        self
    }

    pub fn build(self) -> TreeGridFamilyParams {
        TreeGridFamilyParams {
            n_trees: self.n_trees,
            bagged: self.bagged,
            tg_params: self.tg_params_builder.build(),
            combination_strategy: self.combination_strategy,
            similarity_threshold: self.similarity_threshold,
            aggregation_method: self.aggregation_method,
        }
    }
}

impl Default for TreeGridFamilyParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for TreeGridFamilyParams {
    fn default() -> Self {
        TreeGridFamilyParamsBuilder::new().build()
    }
}
