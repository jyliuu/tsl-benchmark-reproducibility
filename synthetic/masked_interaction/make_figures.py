"""Partial-dependence and ICE figures of the synthetic masked-interaction study.

Loads the fitted TSL, EBM and XGBoost models and writes, under the paper's
file names:

  pd_x1_all_models.pdf             Fig. 3 (left): 1D PD of x1 for TSL, EBM, XGBoost
  pd_difference_plot_x{1,2,3}.pdf  Fig. 3: stage-1 PD_{+,j}, PD_{-,j} per feature,
                                   constants C_+, C_- in the panel title
  synthetic_pd_difference_plot.pdf Fig. 12: PD_{+,j}, PD_{-,j} for both stages
  ice_x1_{tsl,ebm,xgboost}.pdf     Fig. 11: ICE curves of x1 with the PD overlay

The PD/ICE background is a 4,000-point sample from the paper DGP (seed 0),
independent of the training data.

    python make_figures.py                                  # shipped models
    python make_figures.py --models-dir <refit dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tsl_py import TSL
from tsl_py.plot import pd_difference_plot, plot_ice
from tsl_py.plot._common import (
    PALETTE,
    PALETTE_CYCLE,
    _apply_data_density,
    _stage_backbone_tilt,
)

from dgp import FEATURE_NAMES, PAPER_DGP, make_dataset

HERE = Path(__file__).resolve().parent


def save_pd_difference_split_panels(result, model, out: Path, X_background, stage: int = 0):
    """One square PDF per feature for one stage: ``pd_difference_plot_x{j}.pdf``.

    Re-draws the panels of ``result`` (a ``pd_difference_plot`` result). The
    dotted overlay is the backbone scaled by sqrt(C_+ C_-).
    """
    stage_predictor = model.stage_predictors[stage]
    constants = {}
    for i, feat_idx in enumerate(result.feature_indices):
        x_vals = result.x_grids[i]
        f_plus = result.f_plus[i, :, stage]
        f_minus = result.f_minus[i, :, stage]
        c_plus, c_minus = result.constants[i, stage]
        feat_name = result.feature_names[i]
        j = feat_idx + 1

        # f_minus and c_minus carry the sign of the subtracted product.
        y_plus, y_minus = f_plus, -f_minus
        diff = y_plus - y_minus

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.fill_between(x_vals, y_minus, y_plus, where=(diff >= 0), color="#34d399", alpha=0.28)
        ax.fill_between(x_vals, y_minus, y_plus, where=(diff < 0), color="#f87171", alpha=0.28)
        ax.plot(x_vals, y_plus, lw=1.7, color="#10b981", alpha=0.95,
                label=rf"$\mathrm{{PD}}_{{+,{j}}}$")
        ax.plot(x_vals, y_minus, lw=1.7, color="#dc2626", alpha=0.95,
                label=rf"$\mathrm{{PD}}_{{-,{j}}}$")

        product = c_plus * (-c_minus)
        if product > 0:
            backbone, _ = _stage_backbone_tilt(stage_predictor, feat_idx, x_vals)
            ax.plot(x_vals, backbone * np.sqrt(product), lw=2.0, color=PALETTE["neutral_dark"],
                    ls=":", alpha=0.95, label=r"$\sqrt{C_+ C_-}\,b_j$")
        _apply_data_density(ax, X_background[:, feat_idx], kind="rug")
        ax.axhline(0, color=PALETTE["neutral_dark"], ls="--", lw=0.5, alpha=0.5)
        ax.set_xlabel(f"${feat_name}$", fontsize=12)
        ax.set_ylabel(rf"$\mathrm{{PD}}_{{\pm,{j}}}$", fontsize=12)
        c_minus_disp = -c_minus
        ax.set_title(
            f"$C_+={c_plus:.4f}$, $C_-={c_minus_disp:.4f}$"
            if abs(c_plus) < 1000 and abs(c_minus_disp) < 1000
            else f"$C_+={c_plus:.2e}$, $C_-={c_minus_disp:.2e}$",
            fontsize=12, color=PALETTE["neutral_dark"], fontweight="semibold",
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=10)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        path = out / f"pd_difference_plot_{feat_name}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {path}")
        constants[feat_name] = {"C_plus": float(c_plus), "C_minus": float(c_minus_disp)}
    return constants


class _XGBPredictor:
    """``predict(np.ndarray)`` through ``xgboost.Booster`` (no sklearn wrapper)."""

    def __init__(self, path: Path):
        import xgboost as xgb

        self._xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        return self.booster.predict(self._xgb.DMatrix(X_arr))


def _ice_1d(predict_fn, X_ref, feat_idx, x_grid, n_ice, seed):
    """ICE matrix of shape (n_ice, len(x_grid))."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X_ref.shape[0], size=min(n_ice, X_ref.shape[0]), replace=False)
    X_sel = X_ref[idx]
    p = X_ref.shape[1]
    batch = np.repeat(X_sel, repeats=x_grid.shape[0], axis=0).reshape(-1, p)
    batch[:, feat_idx] = np.tile(x_grid, reps=X_sel.shape[0])
    return predict_fn(batch).reshape(X_sel.shape[0], x_grid.shape[0])


def _plot_ice(out: Path, model_name: str, x_grid, ice, pd) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in range(ice.shape[0]):
        ax.plot(x_grid, ice[k], color=PALETTE["backbone"], alpha=0.10, lw=1)
    ax.plot(x_grid, pd, color=PALETTE["neutral_dark"], lw=2.5, label="PDP")
    ax.axhline(0, color=PALETTE["neutral_dark"], ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"$x_1$", fontsize=12)
    ax.set_ylabel("prediction", fontsize=12)
    ax.set_title(f"{model_name} — ICE for $x_1$", color=PALETTE["neutral_dark"], fontweight="semibold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = out / f"ice_x1_{model_name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def _plot_pd_x1_all_models(out: Path, x_grid, pd_tsl, pd_ebm, pd_xgb) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(x_grid, pd_tsl, lw=2.2, color=PALETTE_CYCLE[0], label="TSL")
    ax.plot(x_grid, pd_ebm, lw=2.2, color=PALETTE_CYCLE[1], label="EBM")
    ax.plot(x_grid, pd_xgb, lw=2.2, color=PALETTE_CYCLE[2], label="XGBoost")
    ax.axhline(0, color=PALETTE["neutral_dark"], ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel(r"$x_1$", fontsize=12)
    ax.set_ylabel(r"$\mathrm{PD}_1(x_1)$", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = out / "pd_x1_all_models.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def main(models_dir: Path, out: Path, n: int, seed: int) -> None:
    import joblib

    out.mkdir(parents=True, exist_ok=True)
    X, y = make_dataset(n=n, seed=seed, **PAPER_DGP)
    summary: dict = {"background": {"n": n, "seed": seed}}

    model = TSL.load(str(models_dir / "tsl_model.bin"))
    rmse = float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))
    print(f"TSL: {len(model.stage_predictors)} stages, RMSE on the background sample = {rmse:.4f}")
    summary["tsl_background_rmse"] = rmse

    print("PD difference plot (both stages) ...")
    r = pd_difference_plot(model, X, feature_names=FEATURE_NAMES, grid_points=200,
                           show_data_density="rug")
    r.fig.savefig(out / "synthetic_pd_difference_plot.pdf", bbox_inches="tight")
    plt.close(r.fig)
    print(f"  wrote {out / 'synthetic_pd_difference_plot.pdf'}")
    summary["constants_by_stage"] = {
        f"stage{s + 1}": {
            name: {"C_plus": float(r.constants[i, s][0]), "C_minus": float(-r.constants[i, s][1])}
            for i, name in enumerate(r.feature_names)
        }
        for s in range(r.constants.shape[1])
    }

    print("Stage-1 PD difference panels ...")
    save_pd_difference_split_panels(r, model, out, X_background=X, stage=0)

    print("TSL ICE for x1 ...")
    r_ice = plot_ice(model, X, "x1", feature_names=FEATURE_NAMES, n_ice=200, grid_points=200, seed=seed)
    r_ice.fig.savefig(out / "ice_x1_tsl.pdf", bbox_inches="tight")
    plt.close(r_ice.fig)
    print(f"  wrote {out / 'ice_x1_tsl.pdf'}")

    x1_grid = np.linspace(X[:, 0].min(), X[:, 0].max(), 200)

    # TSL 1D PD of x1, summed over stages (model-native PD on the empirical joint).
    X_grid = np.tile(X.mean(axis=0), (x1_grid.size, 1))
    X_grid[:, 0] = x1_grid
    _, pd_values = model.compute_first_order_partial_dependence_functions(X_grid, X)[0]
    pd_tsl = (pd_values[:, ::2] + pd_values[:, 1::2]).sum(axis=1)

    ebm = joblib.load(models_dir / "ebm_model.pkl")
    xgb_model = _XGBPredictor(models_dir / "xgb_model.json")

    print("EBM ICE for x1 ...")
    ice_ebm = _ice_1d(lambda A: ebm.predict(A), X, 0, x1_grid, n_ice=200, seed=seed)
    pd_ebm = ice_ebm.mean(axis=0)
    _plot_ice(out, "ebm", x1_grid, ice_ebm, pd_ebm)

    print("XGBoost ICE for x1 ...")
    ice_xgb = _ice_1d(xgb_model.predict, X, 0, x1_grid, n_ice=200, seed=seed)
    pd_xgb = ice_xgb.mean(axis=0)
    _plot_ice(out, "xgboost", x1_grid, ice_xgb, pd_xgb)

    print("1D PD of x1 for all models ...")
    _plot_pd_x1_all_models(out, x1_grid, pd_tsl, pd_ebm, pd_xgb)
    summary["pd_x1_max_abs"] = {
        "tsl": float(np.abs(pd_tsl).max()),
        "ebm": float(np.abs(pd_ebm).max()),
        "xgboost": float(np.abs(pd_xgb).max()),
    }

    (out / "figure_numbers.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, default=HERE / "models",
                        help="directory with tsl_model.bin, ebm_model.pkl, xgb_model.json")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--n", type=int, default=4000, help="background sample size")
    parser.add_argument("--seed", type=int, default=0, help="background sample seed")
    args = parser.parse_args()
    main(args.models_dir, args.out, args.n, args.seed)
