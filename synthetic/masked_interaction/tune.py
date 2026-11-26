"""Optuna tuning of TSL, EBM or XGBoost on the synthetic masked-interaction DGP.

Protocol (paper Sec. 7.2 / App. G):
  * Optuna TPE sampler, 20,000 trials per model (``--n-trials``);
  * every trial fits on a fresh 10,000-point sample from the paper DGP
    (seed = ``--seed`` + 10,000 + trial number) and is scored by the MSE on one
    independent 50,000-point validation sample (seed = ``--seed`` + 1,000),
    shared by all trials;
  * search spaces: TSL (R <= 2) Table 2, EBM Table 9, XGBoost Table 5 with
    max_depth fixed to 3 and n_estimators in [10, 100].

``--train-sample fixed`` draws the training sample once (seed = ``--seed``)
and reuses it in every trial.

The study is stored as an Optuna journal log in ``--out`` and resumes when the
script is rerun with the same arguments; ``best.json`` holds the best trial.
refit.py takes ``best.json`` through ``--params``.

    python tune.py --model ebm                     # 20,000 trials
    python tune.py --model tsl --n-trials 3 --out /tmp/smoke_tsl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from dgp import FEATURE_NAMES, PAPER_DGP, make_dataset

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------


def space_tsl(trial) -> dict:
    """TSL (R <= 2), paper Table 2; n_trees fixed to 200, bagged grids."""
    return dict(
        alpha=trial.suggest_float("alpha", 1e-6, 1.0, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        decay=trial.suggest_float("decay", 0.2, 1.0),
        epochs=trial.suggest_int("epochs", 1, 2),
        min_interval_samples=trial.suggest_int("min_interval_samples", 1, 99),
        n_iter=trial.suggest_int("n_iter", 10, 250),
        refinement_strategy=trial.suggest_categorical("refinement_strategy", ["l2", "huber"]),
        similarity_threshold=trial.suggest_float("similarity_threshold", 0.0, 1.0),
        split_try=trial.suggest_int("split_try", 2, 19),
        update_clamp=trial.suggest_float("update_clamp", 0.5, 35.0),
    )


TSL_FIXED = dict(
    n_trees=200, bagged=True, split_strategy="random", complexity_penalty=0.0,
    min_split_loss=0.0, prior_sample_size=0.0, tilt_tau=0.0, tilt_rho=0.0,
)


def space_ebm(trial) -> dict:
    """EBM, paper Table 9."""
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        max_bins=trial.suggest_int("max_bins", 64, 256),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 200),
        max_rounds=trial.suggest_int("max_rounds", 10, 500),
        outer_bags=trial.suggest_int("outer_bags", 4, 20),
        smoothing_rounds=trial.suggest_int("smoothing_rounds", 0, 500),
        interactions=trial.suggest_int("interactions", 0, 20),
        max_interaction_bins=trial.suggest_int("max_interaction_bins", 16, 64),
    )


def space_xgboost(trial) -> dict:
    """XGBoost, paper Table 5 with max_depth = 3 and n_estimators in [10, 100]."""
    return dict(
        n_estimators=trial.suggest_int("n_estimators", 10, 100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.3, 0.9),
        gamma=trial.suggest_float("gamma", 0.01, 100.0, log=True),
        reg_alpha=trial.suggest_float("reg_alpha", 0.01, 100.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 0.0, 1.0),
    )


XGB_FIXED = dict(max_depth=3, tree_method="hist")

SPACES = {"tsl": space_tsl, "ebm": space_ebm, "xgboost": space_xgboost}


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def make_estimator(model: str, params: dict, seed: int, n_jobs: int):
    """Unfitted estimator with ``predict(np.ndarray)``; ``params`` are the tuned ones."""
    if model == "tsl":
        from tsl_py.sklearn import TSLRegressor

        return TSLRegressor(**{**TSL_FIXED, **params, "seed": seed, "verbosity": 0})
    if model == "ebm":
        from interpret.glassbox import ExplainableBoostingRegressor

        return ExplainableBoostingRegressor(**params, random_state=seed, n_jobs=n_jobs)
    if model == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(**{**XGB_FIXED, **params}, random_state=seed, n_jobs=n_jobs)
    raise ValueError(model)


def as_input(model: str, X: np.ndarray):
    if model == "ebm":
        import pandas as pd

        return pd.DataFrame(X, columns=FEATURE_NAMES)
    return X


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(SPACES))
    parser.add_argument("--n-trials", type=int, default=20_000)
    parser.add_argument("--n-train", type=int, default=10_000)
    parser.add_argument("--n-val", type=int, default=50_000)
    parser.add_argument("--train-sample", choices=["fresh", "fixed"], default="fresh")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4,
                        help="threads per fit (EBM n_jobs, XGBoost n_jobs, TSL RAYON_NUM_THREADS)")
    parser.add_argument("--out", type=Path, default=None, help="default: tuning/<model>/")
    args = parser.parse_args()

    os.environ.setdefault("RAYON_NUM_THREADS", str(args.n_jobs))
    import optuna

    out = args.out or HERE / "tuning" / args.model
    out.mkdir(parents=True, exist_ok=True)

    X_val, y_val = make_dataset(args.n_val, seed=args.seed + 1000, **PAPER_DGP)
    X_val_in = as_input(args.model, X_val)
    fixed_train = make_dataset(args.n_train, seed=args.seed, **PAPER_DGP) if args.train_sample == "fixed" else None
    space = SPACES[args.model]

    def objective(trial):
        params = space(trial)
        if fixed_train is None:
            X, y = make_dataset(args.n_train, seed=args.seed + 10_000 + trial.number, **PAPER_DGP)
        else:
            X, y = fixed_train
        est = make_estimator(args.model, params, args.seed, args.n_jobs)
        est.fit(as_input(args.model, X), y)
        pred = np.asarray(est.predict(X_val_in), dtype=np.float64)
        return float(np.mean((pred - y_val) ** 2))

    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(out / "optuna_study.log"))
    )
    study = optuna.create_study(
        study_name=f"synthetic_masked_interaction_{args.model}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True),
    )
    remaining = args.n_trials - len(study.trials)
    print(f"{args.model}: {len(study.trials)} trials in {out}, running {max(remaining, 0)} more")
    t0 = time.time()
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, catch=(Exception,))

    best = study.best_trial
    fixed = {"tsl": TSL_FIXED, "xgboost": XGB_FIXED, "ebm": {}}[args.model]
    result = {
        "model": args.model,
        "best_params": {**fixed, **best.params,
                        ("seed" if args.model == "tsl" else "random_state"): args.seed},
        "best_val_mse": best.value,
        "best_trial": best.number,
        "n_trials": len(study.trials),
        "protocol": {
            "n_train": args.n_train, "n_val": args.n_val, "train_sample": args.train_sample,
            "seed": args.seed, "dgp": PAPER_DGP,
        },
        "elapsed_s_this_run": round(time.time() - t0, 1),
    }
    (out / "best.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
