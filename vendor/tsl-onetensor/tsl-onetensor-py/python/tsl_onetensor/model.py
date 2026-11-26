from typing import Optional

import numpy as np

from tsl_onetensor._tsl_onetensor import TSLOneTensor as _TSLOneTensor
from tsl_onetensor._tsl_onetensor import FitResult
from tsl_onetensor._tsl_onetensor import TreeGrid as _TreeGrid
from tsl_onetensor.wrapper import PythonWrapperClassBase

COMBINATION_STRATEGY_MAP = {
    "arith_mean": 1,
    "median": 2,
    "arith_geom_mean": 3,
    "geom_mean": 4,
}

IDENTIFICATION_STRATEGY_MAP = {
    "none": 0,
    "l2": 1,
}

REFINEMENT_STRATEGY_MAP = {
    "l2": 1,
    "huber": 2,
    "l2_honest": 3,
    "huber_honest": 4,
}

SPLIT_STRATEGY_MAP = {
    "random": 1,
    "best_split": 2,
    "top_k": 3,
}

CONSTRAINT_STRATEGY_MAP = {
    "none": 0,
    "one_sign": 1,
    "all_positive": 2,
}

SCALING_STRATEGY_MAP = {
    "off": 0,
    "pure_greedy": 1,
    "orthogonal_greedy": 2,
}


class TreeGrid(PythonWrapperClassBase, RustClass=_TreeGrid):
    def __init__(self, tg):
        self._rust_instance = tg

    @classmethod
    def fit(
        cls,
        x: np.typing.NDArray[np.float64],
        y: np.typing.NDArray[np.float64],
        n_iter: int,
        split_try: int,
        colsample_bytree: float,
        complexity_penalty: float = 0.0,
        identification_strategy: str = "l2",
        seed: int = 42,
    ) -> tuple["TreeGrid", "FitResult"]:
        identification_strategy = int(
            IDENTIFICATION_STRATEGY_MAP[identification_strategy]
        )
        tg, fr = _TreeGrid.fit(
            x,
            y,
            n_iter,
            split_try,
            colsample_bytree,
            complexity_penalty,
            identification_strategy,
            seed,
        )
        return cls(tg), fr

    def predict(self, x: np.typing.NDArray[np.float64]) -> np.typing.NDArray[np.float64]:
        return self._rust_instance.predict(x)


class TSLOneTensor(PythonWrapperClassBase, RustClass=_TSLOneTensor):
    def __init__(self, tsl_onetensor_boosted):
        self._rust_instance = tsl_onetensor_boosted

    @classmethod
    def fit(
        cls,
        x: np.typing.NDArray[np.float64],
        y: np.typing.NDArray[np.float64],
        epochs: int,
        n_trees: int,
        n_iter: int,
        split_try: int,
        colsample_bytree: float,
        decay: float = 1.0,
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
        use_mean_tree_grid_preds: bool = False,
        reproject_grid_values: bool = True,
        scaling_strategy: str = "off",
        similarity_threshold: float = 0.0,
        bagged: bool = False,
        seed: int = 42,
        verbosity: int = 1,
        top_k: int = 10,
        must_fill_all_k: bool = True,
        visualdb: Optional[str] = None,
    ) -> tuple["TSLOneTensor", "FitResult"]:
        refinement_strategy = REFINEMENT_STRATEGY_MAP[refinement_strategy]
        split_strategy = SPLIT_STRATEGY_MAP[split_strategy]
        constraint_strategy = CONSTRAINT_STRATEGY_MAP[constraint_strategy]
        combination_strategy = COMBINATION_STRATEGY_MAP[combination_strategy]
        identification_strategy = IDENTIFICATION_STRATEGY_MAP[identification_strategy]
        scaling_strategy = SCALING_STRATEGY_MAP[scaling_strategy]
        tsl_onetensor_boosted, fr = _TSLOneTensor.fit(
            x,
            y,
            epochs,
            decay,
            n_trees,
            n_iter,
            split_try,
            colsample_bytree,
            alpha,
            complexity_penalty,
            min_split_loss,
            min_interval_samples,
            refinement_strategy,
            prior_sample_size,
            update_clamp,
            split_strategy,
            constraint_strategy,
            top_k,
            must_fill_all_k,
            identification_strategy,
            combination_strategy,
            use_mean_tree_grid_preds,
            reproject_grid_values,
            scaling_strategy,
            similarity_threshold,
            bagged,
            seed,
            verbosity,
            visualdb,
        )
        instance = cls(tsl_onetensor_boosted)
        try:
            instance._tree_grid_families_lst = [
                [TreeGrid(tg) for tg in tf.tree_grids]
                for tf in tsl_onetensor_boosted.tree_grid_families
            ]
        except Exception:
            instance._tree_grid_families_lst = []
        return instance, fr

    def predict(self, x: np.typing.NDArray[np.float64]) -> np.typing.NDArray[np.float64]:
        return self._rust_instance.predict(x)

    def save(self, path: str) -> None:
        self._rust_instance.save(path)

    @classmethod
    def load(cls, path: str) -> "TSLOneTensor":
        rust_instance = _TSLOneTensor.load(path)
        instance = cls(rust_instance)
        try:
            instance._tree_grid_families_lst = [
                [TreeGrid(tg) for tg in tf.tree_grids]
                for tf in rust_instance.tree_grid_families
            ]
        except Exception:
            instance._tree_grid_families_lst = []
        return instance

    def save_json(self, path: str) -> None:
        self._rust_instance.save_json(path)

    @classmethod
    def load_json(cls, path: str) -> "TSLOneTensor":
        rust_instance = _TSLOneTensor.load_json(path)
        instance = cls(rust_instance)
        try:
            instance._tree_grid_families_lst = [
                [TreeGrid(tg) for tg in tf.tree_grids]
                for tf in rust_instance.tree_grid_families
            ]
        except Exception:
            instance._tree_grid_families_lst = []
        return instance


__all__ = [
    "TreeGrid",
    "TSLOneTensor",
    "FitResult",
    "COMBINATION_STRATEGY_MAP",
    "IDENTIFICATION_STRATEGY_MAP",
    "REFINEMENT_STRATEGY_MAP",
    "SPLIT_STRATEGY_MAP",
    "CONSTRAINT_STRATEGY_MAP",
    "SCALING_STRATEGY_MAP",
]
