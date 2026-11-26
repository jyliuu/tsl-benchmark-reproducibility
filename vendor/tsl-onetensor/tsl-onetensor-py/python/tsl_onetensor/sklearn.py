"""
Scikit-learn compatible wrappers for TSLOneTensor models.
"""

from typing import Optional

import numpy as np
from sklearn.utils.validation import check_array, check_X_y

try:
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.metrics import r2_score
    from sklearn.utils.validation import check_is_fitted

    _SKLEARN_AVAILABLE = True
except ImportError:
    class BaseEstimator:
        pass

    class RegressorMixin:
        pass

    def check_is_fitted(estimator, attributes=None):
        if not hasattr(
            estimator, attributes if isinstance(attributes, str) else attributes[0]
        ):
            raise RuntimeError(
                "Scikit-learn is required to use this estimator. Please install it."
            )

    def r2_score(*args, **kwargs):
        raise RuntimeError(
            "Scikit-learn is required to use this estimator. Please install it."
        )

    _SKLEARN_AVAILABLE = False

from .model import TSLOneTensor


class TSLOneTensorRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        epochs: int = 10,
        n_trees: int = 10,
        n_iter: int = 10,
        decay: float = 1.0,
        split_try: int = 10,
        colsample_bytree: float = 0.8,
        alpha: float = 0.0,
        complexity_penalty: float = 0.0,
        min_split_loss: float = 0.0,
        min_interval_samples: int = 1,
        refinement_strategy: str = "l2",
        prior_sample_size: float = 0.0,
        update_clamp: float = float("inf"),
        split_strategy: str = "random",
        constraint_strategy: str = "none",
        identification_strategy: str = "l2",
        combination_strategy: str = "arith_geom_mean",
        top_k: int = 10,
        must_fill_all_k: bool = True,
        use_mean_tree_grid_preds: bool = False,
        reproject_grid_values: bool = True,
        scaling_strategy: str = "off",
        similarity_threshold: float = 0.0,
        bagged: bool = False,
        seed: int = 42,
        verbosity: int = 1,
        visualdb: Optional[str] = None,
    ):
        if not _SKLEARN_AVAILABLE:
            raise ImportError(
                "Scikit-learn is required to use TSLOneTensorRegressor. "
                "Please install it (`pip install scikit-learn`)."
            )

        self.epochs = epochs
        self.n_trees = n_trees
        self.n_iter = n_iter
        self.decay = decay
        self.split_try = split_try
        self.colsample_bytree = colsample_bytree
        self.alpha = alpha
        self.complexity_penalty = complexity_penalty
        self.min_split_loss = min_split_loss
        self.min_interval_samples = min_interval_samples
        self.refinement_strategy = refinement_strategy
        self.prior_sample_size = prior_sample_size
        self.update_clamp = update_clamp
        self.split_strategy = split_strategy
        self.constraint_strategy = constraint_strategy
        self.identification_strategy = identification_strategy
        self.combination_strategy = combination_strategy
        self.top_k = top_k
        self.must_fill_all_k = must_fill_all_k
        self.use_mean_tree_grid_preds = use_mean_tree_grid_preds
        self.reproject_grid_values = reproject_grid_values
        self.scaling_strategy = scaling_strategy
        self.similarity_threshold = similarity_threshold
        self.bagged = bagged
        self.seed = seed
        self.verbosity = verbosity
        self.visualdb = visualdb

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=False, dtype=np.float64)
        fitted_instance, fit_result = TSLOneTensor.fit(
            x=X,
            y=y,
            epochs=self.epochs,
            n_trees=self.n_trees,
            n_iter=self.n_iter,
            decay=self.decay,
            split_try=self.split_try,
            colsample_bytree=self.colsample_bytree,
            alpha=self.alpha,
            complexity_penalty=self.complexity_penalty,
            min_split_loss=self.min_split_loss,
            min_interval_samples=self.min_interval_samples,
            refinement_strategy=self.refinement_strategy,
            prior_sample_size=self.prior_sample_size,
            update_clamp=self.update_clamp,
            split_strategy=self.split_strategy,
            constraint_strategy=self.constraint_strategy,
            identification_strategy=self.identification_strategy,
            combination_strategy=self.combination_strategy,
            use_mean_tree_grid_preds=self.use_mean_tree_grid_preds,
            reproject_grid_values=self.reproject_grid_values,
            scaling_strategy=self.scaling_strategy,
            similarity_threshold=self.similarity_threshold,
            bagged=self.bagged,
            seed=self.seed,
            verbosity=self.verbosity,
            top_k=self.top_k,
            must_fill_all_k=self.must_fill_all_k,
            visualdb=self.visualdb,
        )
        self.core_estimator_ = fitted_instance
        self.fit_result_ = fit_result
        return self

    def predict(self, X):
        check_is_fitted(self, "core_estimator_")
        X = check_array(X, accept_sparse=False, dtype=np.float64)
        return self.core_estimator_.predict(X)

    def score(self, X, y):
        check_is_fitted(self, "core_estimator_")
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

    @property
    def tree_grid_families(self):
        check_is_fitted(self, "core_estimator_")
        return self.core_estimator_._tree_grid_families_lst

    def save(self, path: str) -> None:
        check_is_fitted(self, "core_estimator_")
        self.core_estimator_.save(path)

    @classmethod
    def load(cls, path: str) -> "TSLOneTensorRegressor":
        core_estimator = TSLOneTensor.load(path)
        instance = cls.__new__(cls)
        instance.core_estimator_ = core_estimator
        instance.fit_result_ = None
        return instance

    def save_json(self, path: str) -> None:
        check_is_fitted(self, "core_estimator_")
        self.core_estimator_.save_json(path)

    @classmethod
    def load_json(cls, path: str) -> "TSLOneTensorRegressor":
        core_estimator = TSLOneTensor.load_json(path)
        instance = cls.__new__(cls)
        instance.core_estimator_ = core_estimator
        instance.fit_result_ = None
        return instance


__all__ = ["TSLOneTensorRegressor"]
