"""SepALS factor-values figure (Fig. 13): ``figure_3_1_factor_values_sepals.pdf``.

The SepALS model is m(x) = sum_l s_l * prod_k g_k^(l)(x_k). The figure is a
(rank x features) grid with one curve g_k^(l) per panel, drawn over the range
of a 50,000-point test sample (seed + 1) from the distribution the model was
fit on (``--std-x2``/``--std-x3``, defaults as recorded for the shipped model).
Also prints the scale s_1, the test RMSE and least-squares fits of the factors
against x1^2, x2 and (1 + x3).

    python make_figure_sepals.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dgp import make_dataset

HERE = Path(__file__).resolve().parent


def plot_sepals_factors(model, X_background, save_path: Path, grid_points: int = 300):
    n_features = X_background.shape[1]
    n_stages = int(model.rank)
    scales = np.asarray(model.scales_, dtype=float).ravel()
    feature_grids = [
        np.linspace(float(X_background[:, k].min()), float(X_background[:, k].max()), grid_points)
        for k in range(n_features)
    ]
    fig, axes = plt.subplots(n_stages, n_features, figsize=(4 * n_features, 4 * n_stages), squeeze=False)
    for ell in range(n_stages):
        for k in range(n_features):
            ax = axes[ell, k]
            grid = feature_grids[k]
            g = model.factor_values(k, grid)[:, ell]
            ax.plot(grid, g, color="C0", linewidth=1.8, label=rf"$g_{{{k + 1}}}^{{({ell + 1})}}$")
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.set_xlabel(rf"$x_{k + 1}$", fontsize=12)
            ax.set_ylabel(rf"$g_{{{k + 1}}}^{{({ell + 1})}}(x_{k + 1})$", fontsize=12)
            ax.set_title(rf"Rank term $\ell={ell + 1}$: $s_{{{ell + 1}}}={scales[ell]:.4g}$", fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def factor_summary(model, X_test, y_test) -> dict:
    """Scale, test RMSE, and the coefficient c in g_k(x) ~ c * phi_k(x)."""
    rmse = float(np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2)))
    out = {"rank": int(model.rank), "scales": np.asarray(model.scales_).ravel().tolist(), "test_rmse": rmse}
    basis = {0: lambda x: x**2, 1: lambda x: x, 2: lambda x: 1.0 + x}
    names = {0: "g1 ~ c*x1^2", 1: "g2 ~ c*x2", 2: "g3 ~ c*(1+x3)"}
    for k in range(X_test.shape[1]):
        grid = np.linspace(np.quantile(X_test[:, k], 0.01), np.quantile(X_test[:, k], 0.99), 400)
        g = model.factor_values(k, grid)[:, 0]
        phi = basis[k](grid)
        c = float(phi @ g / (phi @ phi))
        resid = float(np.sqrt(np.mean((g - c * phi) ** 2)) / np.sqrt(np.mean(g**2)))
        out[names[k]] = {"c": c, "relative_residual": resid}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", type=Path, default=HERE / "models" / "sepals_model.joblib")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    parser.add_argument("--seed", type=int, default=42, help="training seed; the test sample uses seed + 1")
    parser.add_argument("--std-x2", type=float, default=2.0)
    parser.add_argument("--std-x3", type=float, default=3.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    X_test, y_test = make_dataset(n=50_000, seed=args.seed + 1, noise_std=0.25,
                                  std_x1=1.0, std_x2=args.std_x2, std_x3=args.std_x3)
    model = joblib.load(args.model_path)
    path = args.out / "figure_3_1_factor_values_sepals.pdf"
    plot_sepals_factors(model, X_test, path)
    print(f"  wrote {path}")
    print(json.dumps(factor_summary(model, X_test, y_test), indent=2))


if __name__ == "__main__":
    main()
