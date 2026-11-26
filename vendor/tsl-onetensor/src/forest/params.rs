use crate::{
    family::{
        params::{
            CombinationStrategyParams, ScalingStrategy, TreeGridFamilyParams,
            TreeGridFamilyParamsBuilder,
        },
        Aggregation,
    },
    grid::params::{
        ConstraintParams, IdentificationStrategyParams, RefinementStrategyParams,
        SplitStrategyParams,
    },
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct TSLOneTensorBoostedParams {
    pub epochs: usize,
    pub decay: f64,
    pub tgf_params: TreeGridFamilyParams,
    pub scaling_strategy: ScalingStrategy,
    pub seed: u64,
    pub log_level: String,
    pub visualdb_path: Option<String>,
    pub split_residuals: bool,
}

// Builder for TSLOneTensorBoostedParams
pub struct TSLOneTensorBoostedParamsBuilder {
    epochs: usize,
    decay: f64,
    tgf_params_builder: TreeGridFamilyParamsBuilder,
    scaling_strategy: ScalingStrategy,
    seed: u64,
    log_level: String,
    visualdb_path: Option<String>,
    split_residuals: bool,
}

impl TSLOneTensorBoostedParamsBuilder {
    pub fn new() -> Self {
        Self {
            epochs: 5,
            decay: 1.0,
            tgf_params_builder: TreeGridFamilyParamsBuilder::new(),
            scaling_strategy: ScalingStrategy::Off,
            seed: 42,
            log_level: "info".to_string(),
            visualdb_path: None,
            split_residuals: false,
        }
    }

    pub fn log_level(mut self, log_level: &str) -> Self {
        self.log_level = log_level.to_string();
        self
    }

    pub fn bagged(mut self, bagged: bool) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.bagged(bagged);
        self
    }

    pub fn decay(mut self, decay: f64) -> Self {
        self.decay = decay;
        self
    }

    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn use_mean_tree_grid_preds(mut self, use_mean_tree_grid_preds: bool) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .use_mean_tree_grid_preds(use_mean_tree_grid_preds);
        self
    }

    pub fn aggregation_method(mut self, aggregation_method: Aggregation) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .aggregation_method(aggregation_method);
        self
    }

    pub fn refinement_strategy(mut self, strategy: RefinementStrategyParams) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.refinement_strategy(strategy);
        self
    }

    // Convenience methods for nested parameters
    pub fn n_trees(mut self, n_trees: usize) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.n_trees(n_trees);
        self
    }

    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.n_iter(n_iter);
        self
    }

    pub fn split_strategy(mut self, strategy: SplitStrategyParams) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.split_strategy(strategy);
        self
    }

    pub fn reproject_grid_values(mut self, reproject_grid_values: bool) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .reproject_grid_values(reproject_grid_values);
        self
    }

    pub fn combination_strategy(mut self, combination_strategy: CombinationStrategyParams) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .combination_strategy(combination_strategy);
        self
    }

    pub fn constraint(mut self, constraint_params: ConstraintParams) -> Self {
        self.tgf_params_builder = self.tgf_params_builder.constraint(constraint_params);
        self
    }

    pub fn identification_strategy(
        mut self,
        identification_strategy: IdentificationStrategyParams,
    ) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .identification_strategy(identification_strategy);
        self
    }

    pub fn scaling_strategy(mut self, scaling_strategy: ScalingStrategy) -> Self {
        self.scaling_strategy = scaling_strategy;
        self
    }

    pub fn similarity_threshold(mut self, similarity_threshold: f64) -> Self {
        self.tgf_params_builder = self
            .tgf_params_builder
            .similarity_threshold(similarity_threshold);
        self
    }

    pub fn visualdb_path(mut self, visualdb_path: Option<String>) -> Self {
        self.visualdb_path = visualdb_path;
        self
    }

    pub fn split_residuals(mut self, split_residuals: bool) -> Self {
        self.split_residuals = split_residuals;
        self
    }

    pub fn build(self) -> TSLOneTensorBoostedParams {
        TSLOneTensorBoostedParams {
            epochs: self.epochs,
            decay: self.decay,
            tgf_params: self.tgf_params_builder.build(),
            scaling_strategy: self.scaling_strategy,
            seed: self.seed,
            log_level: self.log_level,
            visualdb_path: self.visualdb_path,
            split_residuals: self.split_residuals,
        }
    }
}

impl Default for TSLOneTensorBoostedParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for TSLOneTensorBoostedParams {
    fn default() -> Self {
        TSLOneTensorBoostedParamsBuilder::new().build()
    }
}
