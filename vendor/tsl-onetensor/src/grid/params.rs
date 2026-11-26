use serde::Serialize;

use crate::grid::{
    constraint::GridConstraint, refinement::RefinementStrategy, splitting::SplitStrategy,
};

#[derive(Debug, Clone)]
pub enum RefinementStrategyType {
    L2,
    Huber,
    L2Honest,
    HuberHonest,
}

#[derive(Debug, Clone)]
pub struct RefinementStrategyParamsBuilder {
    strategy_type: RefinementStrategyType,
    alpha: f64,
    /// Prior sample size for parent anchoring (tau_0).
    /// Interpreted as "how many samples worth of confidence in the parent".
    /// Default: 0.0 (no anchoring). Typical values: 10-50.
    prior_sample_size: f64,
    update_clamp: f64,
}

impl RefinementStrategyParamsBuilder {
    pub fn new() -> Self {
        Self {
            strategy_type: RefinementStrategyType::L2,
            alpha: 0.0,
            prior_sample_size: 0.0,      // Default: no anchoring
            update_clamp: f64::INFINITY, // Default: no clamping
        }
    }

    pub fn l2(mut self) -> Self {
        self.strategy_type = RefinementStrategyType::L2;
        self
    }

    pub fn huber(mut self) -> Self {
        self.strategy_type = RefinementStrategyType::Huber;
        self
    }

    pub fn l2_honest(mut self) -> Self {
        self.strategy_type = RefinementStrategyType::L2Honest;
        self
    }

    pub fn huber_honest(mut self) -> Self {
        self.strategy_type = RefinementStrategyType::HuberHonest;
        self
    }

    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the prior sample size for parent anchoring (tau_0).
    ///
    /// This is interpreted as "how many samples worth of confidence we have that
    /// children should equal their parent". With tau_0 = 30, a child with 10 samples
    /// will be heavily shrunk toward the parent, while a child with 100 samples
    /// will mostly trust its own data.
    ///
    /// Default: 0.0 (no anchoring). Typical values: 10-50.
    pub fn prior_sample_size(mut self, tau_0: f64) -> Self {
        self.prior_sample_size = tau_0;
        self
    }

    /// Backward compatibility alias for prior_sample_size.
    ///
    /// DEPRECATED: Use `prior_sample_size` instead. This method converts the old
    /// strength parameter (0-1) to an approximate prior sample size.
    #[deprecated(since = "0.2.0", note = "Use prior_sample_size instead")]
    pub fn parent_anchor_strength(mut self, strength: f64) -> Self {
        // Convert old strength (0-1) to approximate prior sample size
        // strength=0.5 roughly corresponds to tau_0=30
        let tau_0 = if strength <= 0.0 {
            0.0
        } else {
            30.0 * strength / (1.0 - strength.min(0.99))
        };
        self.prior_sample_size = tau_0;
        self
    }

    pub fn update_clamp(mut self, update_clamp: f64) -> Self {
        self.update_clamp = update_clamp;
        self
    }

    pub fn build(self) -> RefinementStrategyParams {
        match self.strategy_type {
            RefinementStrategyType::L2 => RefinementStrategyParams::L2 {
                alpha: self.alpha,
                prior_sample_size: self.prior_sample_size,
                update_clamp: self.update_clamp,
            },
            RefinementStrategyType::Huber => RefinementStrategyParams::Huber {
                alpha: self.alpha,
                prior_sample_size: self.prior_sample_size,
                update_clamp: self.update_clamp,
            },
            RefinementStrategyType::L2Honest => RefinementStrategyParams::L2Honest {
                alpha: self.alpha,
                prior_sample_size: self.prior_sample_size,
                update_clamp: self.update_clamp,
            },
            RefinementStrategyType::HuberHonest => RefinementStrategyParams::HuberHonest {
                alpha: self.alpha,
                prior_sample_size: self.prior_sample_size,
                update_clamp: self.update_clamp,
            },
        }
    }
}

impl Default for RefinementStrategyParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub enum SplitStrategyType {
    RandomSplit,
    BestSplit,
    TopKSplits,
}

#[derive(Debug, Clone)]
pub struct SplitStrategyParamsBuilder {
    strategy_type: SplitStrategyType,
    split_try: usize,
    colsample_bytree: f64,
    min_interval_samples: usize,
    top_k: usize,
    must_fill_all_k: bool,
    min_split_loss: f64,
    /// Complexity penalty (lambda) for adaptive merge bonus.
    /// Default: 0.0 (no complexity penalty). Typical values: 0.5-2.0.
    complexity_penalty: f64,
}

impl SplitStrategyParamsBuilder {
    pub fn new() -> Self {
        Self {
            strategy_type: SplitStrategyType::RandomSplit,
            split_try: 10,
            colsample_bytree: 1.0,
            min_interval_samples: 1,
            min_split_loss: 0.0,
            complexity_penalty: 0.0, // Default: no complexity penalty
            top_k: 5,
            must_fill_all_k: false,
        }
    }

    pub fn random_split(mut self) -> Self {
        self.strategy_type = SplitStrategyType::RandomSplit;
        self
    }

    pub fn best_split(mut self) -> Self {
        self.strategy_type = SplitStrategyType::BestSplit;
        self
    }

    pub fn top_k_splits(mut self) -> Self {
        self.strategy_type = SplitStrategyType::TopKSplits;
        self
    }

    pub fn split_try(mut self, split_try: usize) -> Self {
        self.split_try = split_try;
        self
    }

    pub fn colsample_bytree(mut self, colsample_bytree: f64) -> Self {
        self.colsample_bytree = colsample_bytree;
        self
    }

    pub fn min_interval_samples(mut self, min_interval_samples: usize) -> Self {
        self.min_interval_samples = min_interval_samples;
        self
    }

    pub fn min_split_loss(mut self, min_split_loss: f64) -> Self {
        self.min_split_loss = min_split_loss;
        self
    }

    /// Set the complexity penalty (lambda) for adaptive merge bonus.
    ///
    /// The merge bonus is computed as:
    ///   bonus = lambda * MSE * (log(n)/n + 1/harmonic_mean(n_left, n_right))
    ///
    /// This is BIC-inspired and scale-invariant. Larger lambda encourages simpler models.
    /// Default: 0.0 (no complexity penalty). Typical values: 0.5-2.0.
    pub fn complexity_penalty(mut self, lambda: f64) -> Self {
        self.complexity_penalty = lambda;
        self
    }

    /// Backward compatibility alias for complexity_penalty.
    ///
    /// DEPRECATED: Use `complexity_penalty` instead for adaptive, scale-invariant bonus.
    /// This sets a fixed merge bonus (not scale-invariant).
    #[deprecated(since = "0.2.0", note = "Use complexity_penalty instead")]
    pub fn merge_bonus(self, _merge_bonus: f64) -> Self {
        // For backward compatibility, we ignore the old fixed bonus
        // Users should migrate to complexity_penalty
        log::warn!("merge_bonus is deprecated; use complexity_penalty for adaptive bonus");
        self
    }

    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn must_fill_all_k(mut self, must_fill_all_k: bool) -> Self {
        self.must_fill_all_k = must_fill_all_k;
        self
    }

    pub fn build(self) -> SplitStrategyParams {
        match self.strategy_type {
            SplitStrategyType::RandomSplit => SplitStrategyParams::RandomSplit {
                split_try: self.split_try,
                colsample_bytree: self.colsample_bytree,
                min_interval_samples: self.min_interval_samples,
                min_split_loss: self.min_split_loss,
                complexity_penalty: self.complexity_penalty,
            },
            SplitStrategyType::BestSplit => SplitStrategyParams::BestSplit {
                min_interval_samples: self.min_interval_samples,
                min_split_loss: self.min_split_loss,
                complexity_penalty: self.complexity_penalty,
            },
            SplitStrategyType::TopKSplits => SplitStrategyParams::TopKSplits {
                top_k: self.top_k,
                must_fill_all_k: self.must_fill_all_k,
                min_interval_samples: self.min_interval_samples,
                min_split_loss: self.min_split_loss,
                complexity_penalty: self.complexity_penalty,
            },
        }
    }
}

impl Default for SplitStrategyParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// Random splitting (non-exact) is deprecated in favor of exact splitter only.

#[derive(Debug, Clone, Serialize)]
pub enum SplitStrategyParams {
    // Keep only these three strategies
    RandomSplit {
        split_try: usize,
        colsample_bytree: f64,
        min_interval_samples: usize,
        min_split_loss: f64,
        /// Complexity penalty (lambda) for adaptive merge bonus.
        complexity_penalty: f64,
    },
    BestSplit {
        min_interval_samples: usize,
        min_split_loss: f64,
        complexity_penalty: f64,
    },
    TopKSplits {
        top_k: usize,
        must_fill_all_k: bool,
        min_interval_samples: usize,
        min_split_loss: f64,
        complexity_penalty: f64,
    },
}

impl SplitStrategyParams {
    // Non-exact splitting is removed; callers should use get_split_strategy_exact

    pub fn get_split_strategy(&self) -> SplitStrategy {
        match self {
            SplitStrategyParams::BestSplit {
                min_interval_samples,
                complexity_penalty,
                min_split_loss,
            } => SplitStrategy::Best {
                min_interval_samples: *min_interval_samples,
                complexity_penalty: *complexity_penalty,
                min_split_loss: *min_split_loss,
            },
            SplitStrategyParams::TopKSplits {
                top_k,
                must_fill_all_k,
                min_interval_samples,
                complexity_penalty,
                min_split_loss,
            } => SplitStrategy::TopK {
                top_k: *top_k,
                must_fill_all_k: *must_fill_all_k,
                min_interval_samples: *min_interval_samples,
                complexity_penalty: *complexity_penalty,
                min_split_loss: *min_split_loss,
            },
            SplitStrategyParams::RandomSplit {
                split_try,
                colsample_bytree,
                min_interval_samples,
                complexity_penalty,
                min_split_loss,
            } => SplitStrategy::Random {
                split_try: *split_try,
                colsample_bytree: *colsample_bytree,
                min_interval_samples: *min_interval_samples,
                complexity_penalty: *complexity_penalty,
                min_split_loss: *min_split_loss,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum RefinementStrategyParams {
    L2 {
        alpha: f64,
        /// Prior sample size for parent anchoring (tau_0).
        /// Interpreted as "how many samples worth of confidence in the parent".
        prior_sample_size: f64,
        update_clamp: f64,
    },
    Huber {
        alpha: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
    L2Honest {
        alpha: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
    HuberHonest {
        alpha: f64,
        prior_sample_size: f64,
        update_clamp: f64,
    },
}

impl RefinementStrategyParams {
    pub fn get_refinement_strategy(&self) -> RefinementStrategy {
        match self {
            RefinementStrategyParams::L2 {
                alpha,
                prior_sample_size,
                update_clamp,
            } => RefinementStrategy::L2Refinement {
                alpha: *alpha,
                prior_sample_size: *prior_sample_size,
                update_clamp: *update_clamp,
            },
            RefinementStrategyParams::Huber {
                alpha,
                prior_sample_size,
                update_clamp,
            } => RefinementStrategy::HuberRefinement {
                alpha: *alpha,
                c: 1.345,
                prior_sample_size: *prior_sample_size,
                update_clamp: *update_clamp,
            },
            RefinementStrategyParams::L2Honest {
                alpha,
                prior_sample_size,
                update_clamp,
            } => RefinementStrategy::L2RefinementHonest {
                alpha: *alpha,
                prior_sample_size: *prior_sample_size,
                update_clamp: *update_clamp,
            },
            RefinementStrategyParams::HuberHonest {
                alpha,
                prior_sample_size,
                update_clamp,
            } => RefinementStrategy::HuberRefinementHonest {
                alpha: *alpha,
                c: 1.345,
                prior_sample_size: *prior_sample_size,
                update_clamp: *update_clamp,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum IdentificationStrategyParams {
    L2,
    None,
}

pub enum ConstraintType {
    OneSign,
    AllPositive,
    None,
}

pub struct ConstraintParamsBuilder {
    constraint_type: ConstraintType,
}

impl Default for ConstraintParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintParamsBuilder {
    pub fn new() -> Self {
        Self {
            constraint_type: ConstraintType::None,
        }
    }

    pub fn one_sign(mut self) -> Self {
        self.constraint_type = ConstraintType::OneSign;
        self
    }

    pub fn all_positive(mut self) -> Self {
        self.constraint_type = ConstraintType::AllPositive;
        self
    }

    pub fn none(mut self) -> Self {
        self.constraint_type = ConstraintType::None;
        self
    }

    pub fn build(self) -> ConstraintParams {
        match self.constraint_type {
            ConstraintType::OneSign => ConstraintParams::OneSign,
            ConstraintType::AllPositive => ConstraintParams::AllPositive,
            ConstraintType::None => ConstraintParams::NoConstraint,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub enum ConstraintParams {
    #[default]
    NoConstraint,
    AllPositive,
    OneSign,
}

impl ConstraintParams {
    pub fn get_constraint(&self) -> GridConstraint {
        match self {
            ConstraintParams::NoConstraint => GridConstraint::NoConstraint,
            ConstraintParams::OneSign => GridConstraint::OneSignConstraint,
            ConstraintParams::AllPositive => GridConstraint::AllPositiveConstraint,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TreeGridParams {
    pub n_iter: usize,
    pub split_strategy_params: SplitStrategyParams,
    pub reproject_grid_values: bool,
    pub identification_strategy_params: IdentificationStrategyParams,
    pub refinement_strategy_params: RefinementStrategyParams,
    #[serde(skip)]
    pub constraint_params: ConstraintParams,
}

// Builder for TreeGridParams
#[derive(Debug, Clone)]
pub struct TreeGridParamsBuilder {
    n_iter: usize,
    split_strategy_params: SplitStrategyParams,
    identification_strategy_params: IdentificationStrategyParams,
    refinement_strategy_params: RefinementStrategyParams,
    reproject_grid_values: bool,
    constraint_params: ConstraintParams,
}

impl TreeGridParamsBuilder {
    pub fn new() -> Self {
        Self {
            n_iter: 25,
            split_strategy_params: SplitStrategyParams::RandomSplit {
                split_try: 10,
                colsample_bytree: 1.0,
                min_interval_samples: 1,
                min_split_loss: 0.0,
                complexity_penalty: 0.0,
            },

            identification_strategy_params: IdentificationStrategyParams::L2,
            refinement_strategy_params: RefinementStrategyParams::L2 {
                alpha: 0.0,
                prior_sample_size: 0.0,
                update_clamp: f64::INFINITY,
            },
            reproject_grid_values: false,
            constraint_params: ConstraintParams::NoConstraint,
        }
    }

    pub fn n_iter(mut self, n_iter: usize) -> Self {
        self.n_iter = n_iter;
        self
    }

    pub fn split_strategy(mut self, strategy: SplitStrategyParams) -> Self {
        self.split_strategy_params = strategy;
        self
    }

    pub fn identification_strategy(mut self, strategy: IdentificationStrategyParams) -> Self {
        self.identification_strategy_params = strategy;
        self
    }

    pub fn refinement_strategy(mut self, strategy: RefinementStrategyParams) -> Self {
        self.refinement_strategy_params = strategy;
        self
    }

    pub fn reproject_grid_values(mut self, reproject_grid_values: bool) -> Self {
        self.reproject_grid_values = reproject_grid_values;
        self
    }

    pub fn constraint(mut self, constraint_params: ConstraintParams) -> Self {
        self.constraint_params = constraint_params;
        self
    }

    pub fn build(self) -> TreeGridParams {
        TreeGridParams {
            n_iter: self.n_iter,
            split_strategy_params: self.split_strategy_params,
            identification_strategy_params: self.identification_strategy_params,
            refinement_strategy_params: self.refinement_strategy_params,
            reproject_grid_values: self.reproject_grid_values,
            constraint_params: self.constraint_params,
        }
    }
}

impl Default for TreeGridParamsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for TreeGridParams {
    fn default() -> Self {
        TreeGridParamsBuilder::new().build()
    }
}
