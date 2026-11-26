"""Bike Sharing example. Fits or loads a TSL model and renders:

  * pd_difference_plot.pdf
      First-order PD with PD+/PD- and sqrt(C+ C-) * b overlay for
      hour, weekday, temp, feel_temp, and workingday, with a global row.
      [library: pd_difference_plot]

  * tilt_diagnostics.pdf
      Four-curve tilt diagnostics per (stage, feature) cell — tanh(d_j),
      B_j*tanh(d_j), tanh(d_j - mean d_j), B_j*tanh(d_j - mean d_j) — for
      hour, weekday, temp, feel_temp, and workingday.
      [library: plot_tilt_diagnostics]

  * pd_hour_workingday_tsl.pdf
      2D PD: hour conditioned on workingday in {0, 1}, one panel per
      stage plus a Total panel.  [library: plot_2d_pd, kind="lines"]

  * pd_hour_workingday_ebm.pdf
      Same plot for the pretrained EBM model (empirical PD via repeated
      `ebm.predict`).

Adapted from `tsl-py/examples/bike_sharing.py` of the TSL repository at
commit 7a4e1e6: only the data/model/output paths differ, and the TSL model
is always loaded from a `.bin` file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tsl_py import TSL
from tsl_py.plot import pd_difference_plot, plot_2d_pd, plot_tilt_diagnostics
from tsl_py.plot._common import PALETTE, PALETTE_CYCLE

FEATURE_NAMES = [
    "year",
    "month",
    "hour",
    "weekday",
    "temp",
    "feel_temp",
    "humidity",
    "windspeed",
    "holiday",
    "workingday",
    "season",
    "weather",
]


def plot_ebm_pd_hour_workingday(
    ebm_model, X: np.ndarray,
    feat_x_name: str, feat_y_name: str,
    feat_y_values, num_points: int, out: Path,
) -> None:
    """EBM 2D partial dependence for `feat_x` conditioned on `feat_y`.

    Empirical PD: for each value of feature_y, fix it, sweep feature_x over
    a grid, average predictions across the empirical distribution of the
    remaining features.
    """
    # EBM expects a DataFrame with its trained feature names.
    if hasattr(ebm_model, "feature_names_in_"):
        ebm_names = list(ebm_model.feature_names_in_)
    else:
        ebm_names = FEATURE_NAMES
    X_df = pd.DataFrame(X, columns=ebm_names)

    fx_min, fx_max = X_df[feat_x_name].min(), X_df[feat_x_name].max()
    x_grid = np.linspace(fx_min, fx_max, num_points)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = PALETTE_CYCLE
    for idx, y_val in enumerate(sorted(feat_y_values)):
        pd_vals = np.zeros(num_points)
        Xb = X_df.copy()
        Xb[feat_y_name] = y_val
        for i, xv in enumerate(x_grid):
            Xb[feat_x_name] = xv
            pd_vals[i] = float(ebm_model.predict(Xb).mean())
        ax.plot(
            x_grid, pd_vals, "o-",
            lw=2.2, ms=4, alpha=0.9,
            color=colors[idx % len(colors)],
            label=f"{feat_y_name} = {y_val:g}",
        )
    ax.axhline(0, color=PALETTE["neutral_dark"], ls="--", alpha=0.4)
    ax.set_xlabel(feat_x_name, fontsize=12)
    ax.set_ylabel("Partial Dependence", fontsize=12)
    ax.set_title(f"EBM PD: {feat_x_name} × {feat_y_name}", fontsize=13,
                 color=PALETTE["neutral_dark"], fontweight="semibold")
    ax.grid(True, alpha=0.25)
    ax.legend()
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = out / f"pd_{feat_x_name}_{feat_y_name}_ebm.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main(
    csv_path: Path, model_path: Path, ebm_path: Optional[Path], out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading Bike Sharing from {csv_path} ...")
    df = pd.read_csv(csv_path, header=None)
    feat_cols = list(range(12))   # 12 features
    target_col = 12               # count
    X = np.ascontiguousarray(df.iloc[:, feat_cols].values.astype(np.float64))
    y = np.ascontiguousarray(df.iloc[:, target_col].values.astype(np.float64))
    print(f"  X shape: {X.shape}")

    print(f"Loading pretrained TSL model from {model_path} ...")
    model = TSL.load(str(model_path))  # legacy .bin format
    pred = model.predict(X)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    print(f"  stages = {len(model.stage_predictors)}  train RMSE = {rmse:.2f}")

    print("PD difference plot (hour, weekday, temp, feel_temp, workingday) ...")
    r = pd_difference_plot(
        model, X,
        features=["hour", "weekday", "temp", "feel_temp", "workingday"],
        feature_names=FEATURE_NAMES, grid_points=200,
        show_global=True,
        show_data_density="rug",
    )
    r.fig.savefig(out / "pd_difference_plot.pdf", bbox_inches="tight")
    plt.close(r.fig)
    print(f"  wrote {out / 'pd_difference_plot.pdf'}")

    print("Tilt diagnostics (hour, weekday, temp, feel_temp, workingday) ...")
    r_tilt_diag = plot_tilt_diagnostics(
        model, X,
        features=["hour", "weekday", "temp", "feel_temp", "workingday"],
        feature_names=FEATURE_NAMES, grid_points=200,
    )
    r_tilt_diag.fig.savefig(out / "tilt_diagnostics.pdf", bbox_inches="tight")
    plt.close(r_tilt_diag.fig)
    print(f"  wrote {out / 'tilt_diagnostics.pdf'}")

    print("TSL PD: hour × workingday (per-stage + total) ...")
    r = plot_2d_pd(
        model, X,
        feature_x="hour", feature_y="workingday",
        feature_names=FEATURE_NAMES,
        grid_points=50, kind="lines", y_values=[0.0, 1.0],
    )
    r.fig.savefig(out / "pd_hour_workingday_tsl.pdf", bbox_inches="tight")
    plt.close(r.fig)
    print(f"  wrote {out / 'pd_hour_workingday_tsl.pdf'}")

    if ebm_path is not None and ebm_path.exists():
        print("EBM PD: hour × workingday ...")
        import joblib
        ebm_model = joblib.load(ebm_path)
        plot_ebm_pd_hour_workingday(
            ebm_model, X,
            feat_x_name="hour", feat_y_name="workingday",
            feat_y_values=[0, 1], num_points=50, out=out,
        )
    else:
        print(f"  skipping EBM PD plot (no EBM model at {ebm_path})")


if __name__ == "__main__":
    _HERE = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Bike Sharing TSL figures")
    parser.add_argument(
        "--csv", type=Path, default=_HERE / "data" / "42712_Bike_Sharing_Demand.csv",
        help="Bike Sharing CSV (12 feature columns + count, no header).",
    )
    parser.add_argument(
        "--model-path", type=Path, default=_HERE / "models" / "tsl_model.bin",
        help="Pretrained TSL model file (legacy .bin).",
    )
    parser.add_argument(
        "--ebm-path", type=Path, default=_HERE / "models" / "ebm_model.pkl",
        help="Pretrained EBM pickle. Set to '' to skip.",
    )
    parser.add_argument("--out", type=Path, default=_HERE.parent / "_build" / "bike_sharing")
    args = parser.parse_args()
    main(
        csv_path=args.csv,
        model_path=args.model_path,
        ebm_path=(args.ebm_path if str(args.ebm_path) else None),
        out=args.out,
    )
