#!/usr/bin/env python3
"""
Tune one (model, dataset) cell of the benchmark.

Usage:

    python scripts/tune.py --model TSL_R2 --task-id 361264          # socmob
    python scripts/tune.py --model XGB_bb --task-id 361266 --split-seeds 42 0 1

Protocol of every recorded cell in ``results/`` (``--split-seeds 42``, the default):

1. Load the OpenML task's dataset with its default target. Categorical and object
   columns are target-encoded with ``category_encoders.TargetEncoder`` (default
   settings); numeric and boolean columns pass through. Inputs with missing values
   after encoding are rejected.
2. One outer split: ``train_test_split(X, y, test_size=1.0 - 0.8, random_state=42)``.
3. Optuna study, ``TPESampler(seed=42, multivariate=True, group=True)``, 200 trials,
   minimising the mean squared error of 10-fold ``cross_val_score`` on the training
   split (integer ``cv=10``, i.e. unshuffled ``KFold``; threading backend).
   Parameters are suggested in the order of ``search_spaces/<name>.json``.
4. The best trial's parameters are set on a fresh estimator, fitted once on the full
   training split and scored once on the test split (RMSE).

Each split seed writes ``run_seed<seed>_<dataset>_<ModelClass>.json`` and an Optuna
JournalStorage log ``<dataset>_<ModelClass>_seed<seed>.log`` under
``<results-root>/<group>/<variant>/<dataset>/<ModelClass>/``. Studies resume from
their log; result files are never deleted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Dict, NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEARCH_SPACE_DIR = ROOT / "search_spaces"

SPLIT_SEED = 42
TRAIN_SPLIT = 0.8
N_TRIALS = 200
CV_FOLDS = 10


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ModelSpec(NamedTuple):
    space: str            # search_spaces/<space>.json
    group: str            # results/<group>/...
    variant: str          # results/<group>/<variant>/...
    model_class: str      # results/.../<dataset>/<model_class>/
    estimator: str        # "module:Class"
    ctor: Dict[str, Any]  # constructor arguments of every run


_TSL = "tsl_py.sklearn:TSLRegressor"
_TSL_ONETENSOR = "tsl_onetensor:TSLOneTensorRegressor"
_SEPALS = "sepals:SeparatedALSRegressor"
_EBM = "interpret.glassbox:ExplainableBoostingRegressor"
_LGBM = "lightgbm:LGBMRegressor"
_XGB = "xgboost:XGBRegressor"
_RF = "sklearn.ensemble:RandomForestRegressor"

_TSL_CTOR = {"seed": 42, "verbosity": 0}
_LGBM_CTOR = {"random_state": 42, "verbose": -1, "n_jobs": 5}
_XGB_CTOR = {"objective": "reg:squarederror", "verbosity": 0, "random_state": 42, "n_jobs": 5}

MODELS: Dict[str, ModelSpec] = {
    "TSL_R2":       ModelSpec("tsl_r2",             "interpretable", "tsl_r2",       "TSLRegressor",                 _TSL, _TSL_CTOR),
    "TSL_R10":      ModelSpec("tsl_r10",            "interpretable", "tsl_r10",      "TSLRegressor",                 _TSL, _TSL_CTOR),
    "TSL_1product": ModelSpec("tsl_1product",       "interpretable", "tsl_1product", "TSLRegressorOneTensor",        _TSL_ONETENSOR, _TSL_CTOR),
    "SepALS_r2":    ModelSpec("sepals_r2",          "interpretable", "sepals_r2",    "SeparatedALSRegressor",        _SEPALS, {"random_state": 42, "verbose": False}),
    "SepALS_r10":   ModelSpec("sepals_r10",         "interpretable", "sepals_r10",   "SeparatedALSRegressor",        _SEPALS, {"random_state": 42, "verbose": False}),
    "EBM":          ModelSpec("ebm",                "interpretable", "others",       "ExplainableBoostingRegressor", _EBM, {"random_state": 42, "n_jobs": -2}),
    "LGBM_interp":  ModelSpec("lgbm_interpretable", "interpretable", "others",       "LGBMRegressor",                _LGBM, _LGBM_CTOR),
    "XGB_interp":   ModelSpec("xgb_interpretable",  "interpretable", "others",       "XGBRegressor",                 _XGB, _XGB_CTOR),
    "LGBM_bb":      ModelSpec("lgbm_blackbox",      "blackbox",      "others",       "LGBMRegressor",                _LGBM, _LGBM_CTOR),
    "RF_bb":        ModelSpec("rf_blackbox",        "blackbox",      "others",       "RandomForestRegressor",        _RF, {"random_state": 42, "n_jobs": -1}),
    "XGB_bb":       ModelSpec("xgb_blackbox",       "blackbox",      "others",       "XGBRegressor",                 _XGB, _XGB_CTOR),
}


def import_estimator(path: str):
    """Resolve ``"module:Class"``."""
    import importlib
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def make_estimator(model_key: str, params: dict, estimator: str | None = None):
    """Unfitted estimator with the runs' constructor arguments and ``params`` applied.

    ``estimator`` (``"module:Class"``) substitutes another implementation that takes
    the same parameters.
    """
    spec = MODELS[model_key]
    est = import_estimator(estimator or spec.estimator)(**spec.ctor)
    if params:
        est.set_params(**params)
    return est


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------

def load_search_space(model_key: str) -> Dict[str, dict]:
    """Ordered ``{param: spec}`` from ``search_spaces/<name>.json``."""
    with open(SEARCH_SPACE_DIR / f"{MODELS[model_key].space}.json") as f:
        return json.load(f)


def _sepals_penalty_for_basis(basis: str, penalty_kind: str) -> str:
    # The tent basis takes the multilevel tent penalty; polynomial bases take a
    # degree penalty (the first valid choice, "degree", when the sample is invalid).
    if basis == "tent":
        return "tent_level"
    if basis in ("monomial", "legendre") and penalty_kind not in ("degree", "degree2"):
        return "degree"
    return penalty_kind


def sample_params(trial, space: Dict[str, dict]) -> dict:
    """Suggest every in-study parameter in file order; return estimator kwargs."""
    params: dict = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "fixed" and not spec.get("in_study", True):
            continue
        qname = spec.get("optuna_name", name)
        if kind == "int":
            params[name] = trial.suggest_int(qname, spec["low"], spec["high"])
        elif kind == "float":
            params[name] = trial.suggest_float(qname, spec["low"], spec["high"])
        elif kind == "loguniform":
            params[name] = trial.suggest_float(qname, spec["low"], spec["high"], log=True)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(qname, spec["choices"])
        elif kind == "fixed":
            params[name] = trial.suggest_categorical(qname, [spec["value"]])
        else:
            raise ValueError(f"unknown search-space type {kind!r} for {name}")
    if "basis" in params and "penalty_kind" in params:
        params["penalty_kind"] = _sepals_penalty_for_basis(params["basis"], params["penalty_kind"])
    return params


def constructor_params(space: Dict[str, dict]) -> dict:
    """Constructor arguments that are fixed outside the study."""
    return {k: s["value"] for k, s in space.items()
            if s["type"] == "fixed" and not s.get("in_study", True)}


def best_params_for_refit(study_best_params: dict, space: Dict[str, dict]) -> dict:
    """Map the study's parameter names onto estimator arguments.

    Values are used as stored: for SepALS the final fit takes the sampled
    ``penalty_kind`` (the value recorded in ``best_params``) without the basis
    adjustment applied during the search.
    """
    rename = {s["optuna_name"]: k for k, s in space.items() if "optuna_name" in s}
    return {rename.get(k, k): v for k, v in study_best_params.items()}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_task(task_id: int):
    """Return ``(dataset_name, X, y)`` for an OpenML task, preprocessed as in the runs."""
    import openml
    import pandas as pd
    from category_encoders import TargetEncoder
    from sklearn.compose import ColumnTransformer

    task = openml.tasks.get_task(task_id)
    ds = task.get_dataset()
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    if not isinstance(y, pd.Series):
        y = pd.Series(y)

    cats = list(X.select_dtypes(include=["category", "object"]).columns)
    nums = list(X.select_dtypes(include=["number"]).columns)
    bools = list(X.select_dtypes(include=["bool"]).columns)

    if not cats:
        X = X.copy()
        for col in bools:
            X[col] = X[col].astype(int)
        return ds.name, X.values, y.astype(float).values

    transformers = []
    if nums:
        transformers.append(("num", "passthrough", nums))
    if bools:
        transformers.append(("bool", "passthrough", bools))
    transformers.append(("cat", TargetEncoder(), cats))
    X_proc = ColumnTransformer(transformers=transformers).fit_transform(X, y)
    if hasattr(X_proc, "toarray"):
        X_proc = X_proc.toarray()
    if np.isnan(X_proc).any():
        raise ValueError("input contains NaN values after preprocessing")
    return ds.name, X_proc, y.astype(float).values


def outer_split(X, y, seed: int = SPLIT_SEED):
    """``X_train, X_test, y_train, y_test`` for one outer split."""
    from sklearn.model_selection import train_test_split
    # 1.0 - 0.8 rather than 0.2: the test-set size is ceil(test_size * n), and the
    # two floats round differently for some n.
    return train_test_split(X, y, test_size=1.0 - TRAIN_SPLIT, random_state=seed)


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def result_dir(output_root: Path, model_key: str, dataset_name: str) -> Path:
    m = MODELS[model_key]
    return output_root / m.group / m.variant / dataset_name / m.model_class


def run_seed(model_key: str, task_id: int, seed: int, output_root: Path,
             dataset_name: str, X, y, n_trials: int = N_TRIALS,
             cv_n_jobs: int = -1) -> dict:
    """Tune, refit and score one (model, dataset, split seed); write the run JSON."""
    import optuna
    from joblib import parallel_backend
    from optuna.storages.journal import JournalFileBackend
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import cross_val_score

    start_timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    space = load_search_space(model_key)
    fixed = constructor_params(space)
    model_class = MODELS[model_key].model_class

    out_dir = result_dir(output_root, model_key, dataset_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = outer_split(X, y, seed)

    log_path = out_dir / f"{dataset_name}_{model_class}_seed{seed}.log"
    storage = optuna.storages.JournalStorage(JournalFileBackend(str(log_path)))
    study = optuna.create_study(
        study_name=f"{model_class}_simple",
        storage=storage,
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True),
        direction="minimize",
        load_if_exists=True,
    )

    def objective(trial):
        est = make_estimator(model_key, {**fixed, **sample_params(trial, space)})
        with parallel_backend("threading"):
            scores = cross_val_score(est, X_tr, y_tr, scoring="neg_mean_squared_error",
                                     cv=CV_FOLDS, error_score="raise", n_jobs=cv_n_jobs)
        return -np.mean(scores)

    remaining = n_trials - len(study.trials)
    fit_time = 0.0
    if remaining > 0:
        t0 = time.time()
        # A trial whose predictions are NaN/inf raises ValueError and is marked failed.
        study.optimize(objective, n_trials=remaining, catch=(ValueError,))
        fit_time = time.time() - t0

    best_params = best_params_for_refit(dict(study.best_params), space)
    est = make_estimator(model_key, {**fixed, **best_params})
    est.fit(X_tr, y_tr)
    test_mse = float(mean_squared_error(y_te, est.predict(X_te)))
    test_rmse = float(np.sqrt(test_mse))

    record = {
        "success": True,
        "dataset": dataset_name,
        "model": model_class,
        "split_seed": seed,
        "dataset_config": {"type": "openml_task", "task_id": task_id, "name": dataset_name},
        "n_folds": 1,
        "mean_test_rmse": test_rmse,
        "std_test_rmse": 0.0,
        "min_test_rmse": test_rmse,
        "max_test_rmse": test_rmse,
        "results": [{
            "model": model_class,
            "best_params": best_params,
            "fixed_params": {},
            "best_cv_score": -float(study.best_value),
            "test_mse": test_mse,
            "test_rmse": test_rmse,
            "fit_time": fit_time,
            "dataset": dataset_name,
        }],
        "start_timestamp": start_timestamp,
        "end_timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    out_path = out_dir / f"run_seed{seed}_{dataset_name}_{model_class}.json"
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2, default=str)
    print(f"  wrote {out_path}  (seed={seed}, test RMSE = {test_rmse:.6g})", flush=True)
    return record


def tune(model_key: str, task_id: int, output_root: Path, n_trials: int = N_TRIALS,
         split_seeds=(SPLIT_SEED,), cv_n_jobs: int = -1) -> None:
    """Load the dataset once, then run each split seed in turn."""
    dataset_name, X, y = load_task(task_id)
    for seed in split_seeds:
        run_seed(model_key, task_id, seed, output_root, dataset_name, X, y,
                 n_trials=n_trials, cv_n_jobs=cv_n_jobs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--task-id", type=int, required=True,
                   help="OpenML task ID (e.g. 361264 for socmob; see CTR23_DATASETS "
                        "in regenerate_summary.py).")
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--split-seeds", type=int, nargs="+", default=[SPLIT_SEED],
                   help="Outer-split seeds; each seeds both the 80/20 split and the TPE "
                        "sampler. The recorded runs use 42.")
    p.add_argument("--cv-n-jobs", type=int, default=-1,
                   help="Parallel CV folds (threading backend).")
    args = p.parse_args()
    tune(args.model, args.task_id, args.results_root, n_trials=args.n_trials,
         split_seeds=args.split_seeds, cv_n_jobs=args.cv_n_jobs)


if __name__ == "__main__":
    main()
