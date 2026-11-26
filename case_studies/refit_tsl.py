"""Refit a case-study TSL model from its recorded hyperparameters.

  california-r2   California Housing, TSL R<=2: `best_params` of the benchmark
                  cell results/interpretable/tsl_r2/california_housing, fit on
                  the benchmark's 80/20 training split (train_test_split,
                  test_size=1.0-0.8, random_state=42) with seed=42.
  california-r10  Same for the R<=10 cell (results/interpretable/tsl_r10).
  bike            Bike Sharing, TSL R<=2: the hyperparameters the shipped
                  bike model was fit with, on a 70/15/15 split
                  (train_test_split test_size=0.3, then 0.5, random_state=42),
                  trained on the 70% part with seed=42.

The refit model is saved as a `.bin` and compared with the shipped model:
test RMSE, and the largest absolute prediction difference over all rows.

    python case_studies/refit_tsl.py california-r2 --out california_r2_refit.bin
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tsl_py import TSL
from tsl_py.sklearn import TSLRegressor

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "interpretable"

BIKE_PARAMS = {
    "alpha": 0.8803089322579625,
    "decay": 0.6605604246578963,
    "epochs": 2,
    "min_interval_samples": 76,
    "n_iter": 204,
    "refinement_strategy": "huber",
    "similarity_threshold": 0.9353241275007842,
    "update_clamp": 30.161650399394627,
    "bagged": True,
    "complexity_penalty": 0,
    "min_split_loss": 0,
    "n_trees": 200,
    "prior_sample_size": 0,
    "split_strategy": "random",
    "tilt_rho": 0,
    "tilt_tau": 0,
    "split_try": 3,
    "colsample_bytree": 0.6627200111866474,
}


def _load_csv(path: Path, n_features: int):
    df = pd.read_csv(path, header=None)
    X = np.ascontiguousarray(df.iloc[:, :n_features].values.astype(np.float64))
    y = np.ascontiguousarray(df.iloc[:, n_features].values.astype(np.float64))
    return X, y


def _benchmark_params(cell: str) -> tuple[dict, float]:
    run = next((RESULTS / cell / "california_housing" / "TSLRegressor").glob("run_*.json"))
    result = json.loads(run.read_text())["results"][0]
    return result["best_params"], result["test_rmse"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=["california-r2", "california-r10", "bike"])
    parser.add_argument("--out", type=Path, required=True, help="Output .bin path.")
    args = parser.parse_args()

    if args.model.startswith("california"):
        X, y = _load_csv(HERE / "california" / "data" / "44977_california_housing.csv", 8)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=1.0 - 0.8, random_state=42
        )
        cell = "tsl_r2" if args.model == "california-r2" else "tsl_r10"
        params, recorded = _benchmark_params(cell)
        shipped = HERE / "california" / "models" / (
            "tsl_interpretable.bin" if cell == "tsl_r2" else "tsl_blackbox.bin"
        )
    else:
        X, y = _load_csv(HERE / "bike_sharing" / "data" / "42712_Bike_Sharing_Demand.csv", 12)
        X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.3, random_state=42)
        _, X_test, _, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42)
        params, recorded = BIKE_PARAMS, None
        shipped = HERE / "bike_sharing" / "models" / "tsl_model.bin"

    print(f"params: {params}")
    model = TSLRegressor(seed=42, verbosity=0, **params)
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"fit time: {time.time() - t0:.1f} s on {X_train.shape[0]} rows")
    model.save(str(args.out))
    print(f"saved {args.out}")

    refit = TSL.load(str(args.out))
    reference = TSL.load(str(shipped))
    rmse = lambda m: float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    p_refit, p_ref = refit.predict(X), reference.predict(X)
    print(f"test RMSE refit   : {rmse(refit):.10f}")
    print(f"test RMSE shipped : {rmse(reference):.10f}")
    if recorded is not None:
        print(f"test RMSE recorded: {recorded:.10f}")
    print(f"max |pred refit - pred shipped| over all rows: {np.max(np.abs(p_refit - p_ref)):.6g}")
    print(f"bit-exact predictions: {np.array_equal(p_refit, p_ref)}")


if __name__ == "__main__":
    main()
