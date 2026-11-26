"""Optuna tuning of SepALS on the synthetic masked-interaction DGP.

Protocol (paper App. I.3): Optuna TPE (seed ``--seed``), 200 trials, each
scored by 10-fold cross-validated MSE on a 10,000-point training sample
(seed ``--seed``); search space of paper Table 3 with r_max = 2 and the
monomial basis only. The best configuration is refit on the full training
sample and scored on a 50,000-point test sample (seed ``--seed`` + 1).

Writes ``sepals_model.joblib`` and ``sepals_metadata.json`` to ``--out``.
``--std-x2 2 --std-x3 3`` selects the sampling distribution of the shipped
SepALS model (models/sepals_metadata.json); with it this script reproduces
that model.

    python tune_sepals.py --std-x2 2 --std-x3 3 --out tuning/sepals
    python make_figure_sepals.py --model-path tuning/sepals/sepals_model.joblib --out figures_refit
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from dgp import make_dataset

HERE = Path(__file__).resolve().parent


def sample_params(trial) -> dict:
    """Paper Table 3, r_max = 2, monomial basis (integer ranges inclusive)."""
    return dict(
        rank=trial.suggest_int("rank", 1, 2),
        degree=trial.suggest_int("degree", 2, 10),
        basis="monomial",
        ridge=trial.suggest_float("ridge", 1e-12, 1e-2, log=True),
        smoothness=trial.suggest_float("smoothness", 1e-10, 10.0, log=True),
        penalty_kind=trial.suggest_categorical("penalty_kind", ["degree", "degree2"]),
        max_sweeps=trial.suggest_int("max_sweeps", 10, 100),
        tol=trial.suggest_float("tol", 1e-10, 1e-4, log=True),
        n_init=trial.suggest_int("n_init", 1, 5),
        refit_scales=True,
        fit_intercept=trial.suggest_categorical("fit_intercept", [True, False]),
        random_state=42,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=10_000)
    parser.add_argument("--n-test", type=int, default=50_000)
    parser.add_argument("--std-x2", type=float, default=1.5)
    parser.add_argument("--std-x3", type=float, default=0.8)
    parser.add_argument("--out", type=Path, default=HERE / "tuning" / "sepals")
    args = parser.parse_args()

    import optuna
    from sepals import SeparatedALSRegressor
    from sklearn.model_selection import KFold, cross_val_score

    dgp = dict(noise_std=0.25, std_x1=1.0, std_x2=args.std_x2, std_x3=args.std_x3)
    X_train, y_train = make_dataset(args.n_train, seed=args.seed, **dgp)
    X_test, y_test = make_dataset(args.n_test, seed=args.seed + 1, **dgp)
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    def objective(trial):
        est = SeparatedALSRegressor(**sample_params(trial))
        try:
            scores = cross_val_score(est, X_train, y_train, scoring="neg_mean_squared_error", cv=kf, n_jobs=1)
        except Exception as e:  # ill-conditioned configurations are part of the search space
            print(f"  trial {trial.number} failed: {e}")
            return float("inf")
        return float(-scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    t0 = time.time()
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    print(f"{args.n_trials} trials in {time.time() - t0:.1f}s, best CV MSE {study.best_value:.6f}")

    best_params = dict(study.best_params)
    model = SeparatedALSRegressor(**{**best_params, "basis": "monomial", "refit_scales": True, "random_state": 42})
    model.fit(X_train, y_train)
    train_rmse = float(np.sqrt(np.mean((model.predict(X_train) - y_train) ** 2)))
    test_rmse = float(np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2)))

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / "sepals_model.joblib")
    meta = dict(
        best_params=best_params, best_cv_mse=float(study.best_value),
        train_rmse=train_rmse, test_rmse=test_rmse,
        n_trials=args.n_trials, n_splits=args.n_splits, seed=args.seed,
    )
    (args.out / "sepals_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({**meta, "scales": np.asarray(model.scales_).ravel().tolist(), "dgp": dgp}, indent=2))


if __name__ == "__main__":
    main()
