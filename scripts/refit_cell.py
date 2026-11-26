#!/usr/bin/env python3
"""
Refit one recorded benchmark cell from its best parameters and compare test RMSE.

Usage:

    python scripts/refit_cell.py --group interpretable/tsl_r2 --dataset socmob
    python scripts/refit_cell.py --group blackbox/others --dataset socmob --model XGBRegressor

Reads ``best_params`` and the OpenML task id from the cell's ``run_*.json``,
rebuilds the outer 80/20 split exactly as ``tune.py`` does (seed 42), fits one
estimator on the training split and prints the refit test RMSE next to the
recorded ``test_rmse``. No hyperparameter search is run.

``--estimator module:Class`` fits another implementation with the same
parameters (for example a different build of the same model).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402


def model_key_for(group: str, model_class: str) -> str:
    g, _, variant = group.partition("/")
    for key, spec in tune.MODELS.items():
        if (spec.group, spec.variant, spec.model_class) == (g, variant, model_class):
            return key
    raise SystemExit(f"no model key for group={group!r} model={model_class!r}")


def find_run_json(cell_dir: Path, run_json: str | None) -> Path:
    if run_json:
        return cell_dir / run_json
    def has_result(path: Path) -> bool:
        results = json.loads(path.read_text()).get("results") or [{}]
        return "test_rmse" in results[0]

    # Some cells also hold the record of a failed attempt, which has no test RMSE.
    runs = sorted(p for p in cell_dir.glob("run_*.json")
                  if not p.name.endswith("_ERROR.json") and has_result(p))
    if not runs:
        raise SystemExit(f"no successful run_*.json in {cell_dir}")
    if len(runs) > 1:
        names = ", ".join(p.name for p in runs)
        print(f"note: {len(runs)} run files ({names}); using {runs[0].name} "
              f"(choose with --run-json)", file=sys.stderr)
    return runs[0]


def load_data(task_id: int, cache_dir: Path | None):
    """``tune.load_task``, optionally cached as ``.npz`` (keyed by task id)."""
    if cache_dir is not None:
        path = cache_dir / f"task_{task_id}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=False)
            return str(z["name"]), z["X"], z["y"]
    name, X, y = tune.load_task(task_id)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_dir / f"task_{task_id}.npz", name=name, X=X, y=y)
    return name, X, y


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True,
                   help="results group, e.g. interpretable/tsl_r2 or blackbox/others")
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", help="model class directory (required when the group has several)")
    p.add_argument("--run-json", help="run file name when the cell has several")
    p.add_argument("--results-root", type=Path, default=tune.ROOT / "results")
    p.add_argument("--estimator", help="substitute implementation, 'module:Class'")
    p.add_argument("--cache-dir", type=Path, help="cache preprocessed datasets here")
    p.add_argument("--json-out", type=Path, help="append the result as one JSON line")
    args = p.parse_args()

    base = args.results_root / args.group / args.dataset
    if args.model is None:
        models = sorted(d.name for d in base.iterdir() if d.is_dir())
        if len(models) != 1:
            raise SystemExit(f"{base} holds {models}; pass --model")
        args.model = models[0]
    key = model_key_for(args.group, args.model)
    run_path = find_run_json(base / args.model, args.run_json)
    record = json.loads(run_path.read_text())
    res = record["results"][0]
    best_params = res["best_params"]
    recorded = float(res["test_rmse"])
    task_id = int(record["dataset_config"]["task_id"])

    space = tune.load_search_space(key)
    params = {**tune.constructor_params(space), **best_params}

    name, X, y = load_data(task_id, args.cache_dir)
    X_tr, X_te, y_tr, y_te = tune.outer_split(X, y)

    est = tune.make_estimator(key, params, estimator=args.estimator)
    t0 = time.time()
    est.fit(X_tr, y_tr)
    fit_s = time.time() - t0
    pred = est.predict(X_te)
    from sklearn.metrics import mean_squared_error
    refit = float(np.sqrt(mean_squared_error(y_te, pred)))
    rel = (refit - recorded) / recorded

    estimator = args.estimator or tune.MODELS[key].estimator
    print(f"cell      {args.group}/{args.dataset}/{args.model} ({key}), {run_path.name}")
    print(f"estimator {estimator}")
    print(f"data      task {task_id} ({name}): train {X_tr.shape}, test {X_te.shape}")
    print(f"recorded  test RMSE = {recorded!r}")
    print(f"refit     test RMSE = {refit!r}   ({fit_s:.1f} s)")
    print(f"diff      {refit - recorded:+.6g} ({100 * rel:+.4f} %)"
          + ("   exact" if refit == recorded else ""))

    if args.json_out:
        with open(args.json_out, "a") as f:
            f.write(json.dumps({
                "group": args.group, "dataset": args.dataset, "model": args.model,
                "model_key": key, "run_json": run_path.name, "estimator": estimator,
                "recorded_rmse": recorded, "refit_rmse": refit, "rel_diff": rel,
                "fit_seconds": fit_s, "python": sys.executable,
            }) + "\n")


if __name__ == "__main__":
    main()
