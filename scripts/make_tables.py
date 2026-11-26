#!/usr/bin/env python3
"""
Regenerate the paper's benchmark tables (Table 1 and Table 11) from ``results/``.

Outputs (written to ``tables/`` by default):

- ``table1.tex`` / ``table1.md``   Table 1: the 10 selected datasets, grouped
                                   Best/Near-Best, Competitive, Challenging.
- ``table11.tex`` / ``table11.md`` Table 11: all 27 evaluated datasets through
                                   kings_county, plus the excluded Moneyball row.

Every cell is the test RMSE of the single successful ``run_*.json`` for that
(dataset, model). Rank marks (***)/(**)/(*) are the best/2nd/3rd value within
the Interpretable or the Black-box group of that row, computed at full
precision; the group winner is set in bold.

Usage (from the project root; standard library only):

    python scripts/make_tables.py
    python scripts/make_tables.py --results-dir results --out-dir tables
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regenerate_summary import CTR23_DATASETS  # noqa: E402


@dataclass(frozen=True)
class Column:
    key: str
    group: str          # "interpretable" | "blackbox"
    variant: str        # directory under results/<group>/
    model_class: str    # directory under results/<group>/<variant>/<dataset>/
    latex: str
    md: str


COLUMNS: List[Column] = [
    Column("ebm",        "interpretable", "others",       "ExplainableBoostingRegressor", "EBM",                   "EBM"),
    Column("lgbm_i",     "interpretable", "others",       "LGBMRegressor",                "LGBM",                  "LGBM"),
    Column("xgb_i",      "interpretable", "others",       "XGBRegressor",                 "XGB",                   "XGB"),
    Column("sepals_r2",  "interpretable", "sepals_r2",    "SeparatedALSRegressor",        r"SepALS ($r \le 2$)",   "SepALS (r ≤ 2)"),
    Column("sepals_r10", "interpretable", "sepals_r10",   "SeparatedALSRegressor",        r"SepALS ($r \le 10$)",  "SepALS (r ≤ 10)"),
    Column("tsl_1p",     "interpretable", "tsl_1product", "TSLRegressorOneTensor",        "TSL (1-product)",       "TSL (1-product)"),
    Column("tsl_r2",     "interpretable", "tsl_r2",       "TSLRegressor",                 r"TSL ($R \le 2$)",      "TSL (R ≤ 2)"),
    Column("tsl_r10",    "interpretable", "tsl_r10",      "TSLRegressor",                 r"TSL ($R \le 10$)",     "TSL (R ≤ 10)"),
    Column("lgbm_b",     "blackbox",      "others",       "LGBMRegressor",                "LGBM",                  "LGBM"),
    Column("rf_b",       "blackbox",      "others",       "RandomForestRegressor",        "RF",                    "RF"),
    Column("xgb_b",      "blackbox",      "others",       "XGBRegressor",                 "XGB",                   "XGB"),
]
COL = {c.key: c for c in COLUMNS}
INTERP = [c.key for c in COLUMNS if c.group == "interpretable"]
BLACKBOX = [c.key for c in COLUMNS if c.group == "blackbox"]

# Table 11 row order: ascending n x p, as typeset in the paper.
TABLE11_ROWS = [
    "QSAR_fish_toxicity", "socmob", "energy_efficiency", "forest_fires",
    "airfoil_self_noise", "concrete_compressive_strength", "solar_flare", "cars",
    "auction_verification", "red_wine", "Moneyball", "space_ga",
    "student_performance_por", "abalone", "white_wine", "kin8nm",
    "brazilian_houses", "grid_stability", "geographical_origin_of_music",
    "california_housing", "naval_propulsion_plant", "cps88wages", "cpu_activity",
    "miami_housing", "health_insurance", "pumadyn32nh", "physiochemical_protein",
    "kings_county",
]
# Listed in Table 11 but not evaluated (the dataset contains missing values).
EXCLUDED_ROWS = {"Moneyball"}
EVALUATED = [d for d in TABLE11_ROWS if d not in EXCLUDED_ROWS]

TABLE1_GROUPS: List[Tuple[str, List[str]]] = [
    ("Best/Near-Best", ["brazilian_houses", "auction_verification", "cpu_activity", "miami_housing"]),
    ("Competitive",    ["socmob", "california_housing", "naval_propulsion_plant"]),
    ("Challenging",    ["QSAR_fish_toxicity", "red_wine", "abalone"]),
]

# Decimal places per row as typeset in the paper; every other row uses 4.
TWO_DECIMAL_ROWS = {
    "socmob", "forest_fires", "airfoil_self_noise", "concrete_compressive_strength",
    "cars", "auction_verification", "brazilian_houses", "geographical_origin_of_music",
    "california_housing", "cps88wages", "miami_housing", "physiochemical_protein",
    "kings_county",
}

MARKS = {1: "***", 2: "**", 3: "*"}


# -------------------------------------------------------------------------
# Loading
# -------------------------------------------------------------------------

def _run_rmse(record: dict) -> Optional[float]:
    if not record.get("success", True):
        return None
    if record.get("mean_test_rmse") is not None:
        return float(record["mean_test_rmse"])
    if record.get("test_rmse") is not None:
        return float(record["test_rmse"])
    rmses = [r["test_rmse"] for r in record.get("results") or [] if r.get("test_rmse") is not None]
    return sum(rmses) / len(rmses) if rmses else None


def cell_dir(results_dir: Path, col: Column, dataset: str) -> Path:
    return results_dir / col.group / col.variant / dataset / col.model_class


def load_values(results_dir: Path) -> Dict[Tuple[str, str], float]:
    """{(column key, dataset): test RMSE}, from the successful run JSON(s) of each cell."""
    values: Dict[Tuple[str, str], float] = {}
    for col in COLUMNS:
        for ds in TABLE11_ROWS:
            rmses = []
            for path in sorted(cell_dir(results_dir, col, ds).glob("run_*.json")):
                with open(path) as f:
                    rmse = _run_rmse(json.load(f))
                if rmse is not None:
                    rmses.append(rmse)
            if len(rmses) > 1:
                print(f"WARNING: {len(rmses)} successful runs for {col.key}/{ds}; using their mean",
                      file=sys.stderr)
            if rmses:
                values[(col.key, ds)] = sum(rmses) / len(rmses)
    return values


# -------------------------------------------------------------------------
# Ranking and formatting
# -------------------------------------------------------------------------

def group_ranks(values: Dict[Tuple[str, str], float], ds: str, keys: List[str]) -> Dict[str, int]:
    """Dense rank (1 = lowest RMSE) of each present column within ``keys`` for one dataset."""
    present = {k: values[(k, ds)] for k in keys if (k, ds) in values}
    order = sorted(set(present.values()))
    return {k: order.index(v) + 1 for k, v in present.items()}


def row_ranks(values, ds) -> Dict[str, int]:
    return {**group_ranks(values, ds, INTERP), **group_ranks(values, ds, BLACKBOX)}


def decimals(ds: str) -> int:
    return 2 if ds in TWO_DECIMAL_ROWS else 4


def fmt_value(v: float, ds: str) -> str:
    """Cell text at the row's precision.

    Two-decimal cells are the four-decimal value rounded half-up, which is how
    the published tables were typeset.
    """
    four = f"{v:.4f}"
    if decimals(ds) == 4:
        return four
    return str(Decimal(four).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@dataclass
class Cell:
    value: Optional[str]   # formatted number, or None when missing
    mark: str              # "", "*", "**", "***"
    bold: bool
    missing_note: str = ""  # "excluded" | "unfinished"


def build_row(values, ds) -> Dict[str, Cell]:
    ranks = row_ranks(values, ds)
    row = {}
    for c in COLUMNS:
        if (c.key, ds) not in values:
            note = "excluded" if ds in EXCLUDED_ROWS else "unfinished"
            row[c.key] = Cell(None, "", False, note)
            continue
        r = ranks[c.key]
        row[c.key] = Cell(fmt_value(values[(c.key, ds)], ds), MARKS.get(r, ""), r == 1)
    return row


def latex_cell(cell: Cell) -> str:
    if cell.value is None:
        return "---" if cell.missing_note == "excluded" else r"---$^{\dagger}$"
    v = rf"\textbf{{{cell.value}}}" if cell.bold else cell.value
    return f"{v} ({cell.mark})" if cell.mark else v


def md_cell(cell: Cell) -> str:
    if cell.value is None:
        return "—" if cell.missing_note == "excluded" else "—†"
    v = f"**{cell.value}**" if cell.bold else cell.value
    return f"{v} ({cell.mark.replace('*', chr(92) + '*')})" if cell.mark else v


def latex_escape(s: str) -> str:
    return s.replace("_", r"\_")


LATEX_HEADER = [
    r"\begin{tabular}{lccccccccccc}",
    r"  \toprule",
    r"  & \multicolumn{8}{c}{\textbf{Interpretable}} & \multicolumn{3}{c}{\textbf{Black-box}} \\",
    r"  \cmidrule(lr){2-9} \cmidrule(lr){10-12}",
    "  Dataset & " + " & ".join(c.latex for c in COLUMNS) + r" \\",
    r"  \midrule",
]
LATEX_FOOTER = [r"  \bottomrule", r"\end{tabular}"]


def latex_row(values, ds) -> str:
    row = build_row(values, ds)
    return f"  {latex_escape(ds)} & " + " & ".join(latex_cell(row[c.key]) for c in COLUMNS) + r" \\"


def render_table1_latex(values) -> str:
    lines = list(LATEX_HEADER)
    for i, (title, datasets) in enumerate(TABLE1_GROUPS):
        if i:
            lines.append(r"  \midrule")
        lines.append(rf"  \multicolumn{{12}}{{l}}{{\textit{{{title}}}}} \\")
        lines.extend(latex_row(values, ds) for ds in datasets)
    return "\n".join(lines + LATEX_FOOTER) + "\n"


def render_table11_latex(values) -> str:
    lines = list(LATEX_HEADER) + [latex_row(values, ds) for ds in TABLE11_ROWS]
    return "\n".join(lines + LATEX_FOOTER) + "\n"


def _md_header() -> List[str]:
    head = "| Dataset | " + " | ".join(
        f"{c.md} ({'I' if c.group == 'interpretable' else 'BB'})" for c in COLUMNS) + " |"
    return [head, "|---|" + "---:|" * len(COLUMNS)]


def _md_row(values, ds) -> str:
    row = build_row(values, ds)
    return f"| {ds} | " + " | ".join(md_cell(row[c.key]) for c in COLUMNS) + " |"


MD_LEGEND = (
    "RMSE on the held-out 20% test split; lower is better. (I) = Interpretable group, "
    "(BB) = Black-box group. (\\*\\*\\*)/(\\*\\*)/(\\*) = best/2nd/3rd within the row's group, "
    "bold = group winner."
)


def render_table1_md(values) -> str:
    lines = ["# Table 1: selected benchmark results", "", MD_LEGEND, ""]
    lines += _md_header()
    for title, datasets in TABLE1_GROUPS:
        lines.append(f"| *{title}* |" + " |" * len(COLUMNS))
        lines.extend(_md_row(values, ds) for ds in datasets)
    return "\n".join(lines) + "\n"


def render_table11_md(values) -> str:
    lines = ["# Table 11: full benchmark results", "", MD_LEGEND,
             "— = not evaluated (Moneyball contains missing values); "
             "—† = the run did not finish within the compute budget.", ""]
    lines += _md_header()
    lines.extend(_md_row(values, ds) for ds in TABLE11_ROWS)
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=root / "results")
    p.add_argument("--out-dir", type=Path, default=root / "tables")
    args = p.parse_args()

    values = load_values(args.results_dir)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "table1.tex").write_text(render_table1_latex(values))
    (out / "table11.tex").write_text(render_table11_latex(values))
    (out / "table1.md").write_text(render_table1_md(values))
    (out / "table11.md").write_text(render_table11_md(values))
    print(f"Wrote table1 and table11 (.tex, .md) to {out}")


if __name__ == "__main__":
    main()
