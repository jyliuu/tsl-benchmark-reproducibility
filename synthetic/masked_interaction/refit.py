"""Refit the synthetic masked-interaction models on 100,000 fresh samples.

Fits each model with its best configuration on ``make_dataset(n, seed)`` from
the paper DGP (default n = 100,000, seed = 42) and saves it in the format
make_figures.py reads:

  tsl_model.bin    TSL.save (bincode)
  ebm_model.pkl    joblib pickle of the ExplainableBoostingRegressor
  xgb_model.json   XGBRegressor.save_model

The configuration comes from best_params.json (the shipped models) or from a
tune.py ``best.json`` passed with ``--params``. Each fit is also scored on an
independent 50,000-point test sample (seed + 1).

    python refit.py --model ebm xgboost --out models_refit
    python refit.py --model tsl --params tuning/tsl/best.json --out models_refit
    python make_figures.py --models-dir models_refit --out figures_refit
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
FILENAMES = {"tsl": "tsl_model.bin", "ebm": "ebm_model.pkl", "xgboost": "xgb_model.json"}


def load_params(path: Path, model: str) -> dict:
    data = json.loads(path.read_text())
    if "best_params" in data:  # tune.py best.json
        if data.get("model") != model:
            raise ValueError(f"{path} holds the {data.get('model')} study, not {model}")
        return dict(data["best_params"])
    return dict(data[model]["params"])  # best_params.json


def fit(model: str, params: dict, X: np.ndarray, y: np.ndarray, n_jobs: int):
    if model == "tsl":
        from tsl_py import TSL

        est, _ = TSL.fit(X, y, verbosity=0, **params)
        return est, est.predict
    if model == "ebm":
        import pandas as pd
        from interpret.glassbox import ExplainableBoostingRegressor

        est = ExplainableBoostingRegressor(**params, n_jobs=n_jobs)
        est.fit(pd.DataFrame(X, columns=FEATURE_NAMES), y)
        return est, lambda A: est.predict(pd.DataFrame(A, columns=FEATURE_NAMES))
    if model == "xgboost":
        import xgboost as xgb

        est = xgb.XGBRegressor(**params, n_jobs=n_jobs)
        est.fit(X, y, verbose=False)
        return est, est.predict
    raise ValueError(model)


def save(model: str, est, path: Path) -> None:
    if model == "tsl":
        est.save(str(path))
    elif model == "ebm":
        import joblib

        joblib.dump(est, path)
    else:
        # Booster.save_model works across xgboost/scikit-learn version pairs
        # where XGBRegressor.save_model fails on the estimator-type check.
        est.get_booster().save_model(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", choices=sorted(FILENAMES), default=sorted(FILENAMES))
    parser.add_argument("--params", type=Path, default=HERE / "best_params.json")
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=HERE / "models_refit")
    args = parser.parse_args()

    os.environ.setdefault("RAYON_NUM_THREADS", str(args.n_jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    X, y = make_dataset(args.n, seed=args.seed, **PAPER_DGP)
    X_test, y_test = make_dataset(50_000, seed=args.seed + 1, **PAPER_DGP)

    report = {}
    for model in args.model:
        params = load_params(args.params, model)
        print(f"{model}: fitting on n={args.n} (seed {args.seed}) with {params}")
        t0 = time.time()
        est, predict = fit(model, params, X, y, args.n_jobs)
        elapsed = time.time() - t0
        path = args.out / FILENAMES[model]
        save(model, est, path)
        rmse = float(np.sqrt(np.mean((np.asarray(predict(X_test), dtype=np.float64) - y_test) ** 2)))
        print(f"  {elapsed:.1f}s, test RMSE {rmse:.4f}, saved {path}")
        report[model] = {"params": params, "fit_seconds": round(elapsed, 1), "test_rmse": rmse,
                         "n": args.n, "seed": args.seed}

    report_path = args.out / "refit_report.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    report_path.write_text(json.dumps({**previous, **report}, indent=2))


if __name__ == "__main__":
    main()
