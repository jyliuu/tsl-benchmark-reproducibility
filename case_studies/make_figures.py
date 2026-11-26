"""Render the California Housing and Bike Sharing case-study figures of the paper.

Runs `california/california.py` for both TSL variants and
`bike_sharing/bike_sharing.py` into `_build/`, then copies the files the
paper includes into `figures/` under the paper's filenames.

    python case_studies/make_figures.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# paper filename -> (case study, file written by that case study's script)
PAPER_FIGURES = {
    # Figure 1: spatial backbone and 2D PD, TSL R<=2
    "spatial_backbone_stage1_interpretable.pdf": ("california", "spatial_backbone_stage1_interpretable.pdf"),
    "spatial_pd_stage1_interpretable.pdf": ("california", "spatial_pd_stage1_interpretable.pdf"),
    "spatial_backbone_stage2_interpretable.pdf": ("california", "spatial_backbone_stage2_interpretable.pdf"),
    "spatial_pd_stage2_interpretable.pdf": ("california", "spatial_pd_stage2_interpretable.pdf"),
    # Figure 2: 1D PD comparison, TSL R<=2 stage 1 vs SepALS / EBM / XGBoost
    "pd_comparison_latitude_interpretable.pdf": ("california", "pd_comparison_latitude_interpretable.pdf"),
    "pd_comparison_longitude_interpretable.pdf": ("california", "pd_comparison_longitude_interpretable.pdf"),
    # Figure 5: local explanations, TSL R<=10
    "local_interpretation_intercept_desert_blackbox.pdf": ("california", "local_interpretation_intercept_desert_blackbox.pdf"),
    "local_interpretation_intercept_coastal_blackbox.pdf": ("california", "local_interpretation_intercept_coastal_blackbox.pdf"),
    # Figures 6-7: PD difference plots, TSL R<=10 and R<=2
    "pd_difference_plot_blackbox.pdf": ("california", "pd_difference_plot_blackbox.pdf"),
    "pd_difference_plot_interpretable.pdf": ("california", "pd_difference_plot_interpretable.pdf"),
    # Figure 8: feature importance, TSL R<=10
    "feature_importance_blackbox.pdf": ("california", "feature_importance_blackbox.pdf"),
    # Figure 9: Bike Sharing PD difference plot
    "bike_sharing_pd_difference_plot.pdf": ("bike_sharing", "pd_difference_plot.pdf"),
    # Figure 10: hour x workingday 2D PD, TSL and EBM
    "pd_hour_workingday_tsl.pdf": ("bike_sharing", "pd_hour_workingday_tsl.pdf"),
    "pd_hour_workingday_ebm.pdf": ("bike_sharing", "pd_hour_workingday_ebm.pdf"),
}


def _run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", type=Path, default=HERE / "_build",
                        help="Directory for every figure the scripts write.")
    parser.add_argument("--out", type=Path, default=HERE / "figures",
                        help="Directory for the paper's figure files.")
    parser.add_argument("--california-interpretable-model", type=Path, default=None,
                        help="TSL .bin used in place of california/models/tsl_interpretable.bin.")
    args = parser.parse_args()

    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    py = sys.executable
    for variant in ("interpretable", "blackbox"):
        cmd = [py, str(HERE / "california" / "california.py"),
               "--variant", variant, "--out", str(args.build / "california")]
        if variant == "interpretable" and args.california_interpretable_model is not None:
            cmd += ["--tsl-model", str(args.california_interpretable_model)]
        _run(cmd)
    _run([py, str(HERE / "bike_sharing" / "bike_sharing.py"),
          "--out", str(args.build / "bike_sharing")])

    args.out.mkdir(parents=True, exist_ok=True)
    for paper_name, (case, name) in PAPER_FIGURES.items():
        shutil.copyfile(args.build / case / name, args.out / paper_name)
        print(f"  {args.out / paper_name}")


if __name__ == "__main__":
    main()
