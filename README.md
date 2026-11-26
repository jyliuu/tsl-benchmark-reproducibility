# Reproducibility package: Beyond Additive Decompositions (ICML 2026)

Code, data, fitted models and raw tuning artifacts that reproduce every table
and figure of *Beyond Additive Decompositions: Interpretability Through
Separability* (Liu and Hiabu, ICML 2026,
[PMLR 306](https://proceedings.mlr.press/v306/liu26aw.html)). The TSL implementation itself is
developed at [github.com/jyliuu/TSL](https://github.com/jyliuu/TSL); this
package pins the commit that produced the paper's results.

## Paper results

| Paper | What reproduces it | Output |
|---|---|---|
| Tables 1 and 11 (benchmark RMSE) | `python scripts/make_tables.py` | `tables/table1.tex`, `tables/table11.tex` (+ `.md`) |
| Tables 2–10 (search spaces) | `search_spaces/*.json` | read by `scripts/tune.py` |
| Benchmark tuning (one cell / all cells) | `python scripts/tune.py`, `bash scripts/tune_all.sh`, cluster scripts | `results/` layout |
| A benchmark model from its best parameters | `python scripts/refit_cell.py` | test RMSE of the refit model |
| Figs. 1, 2, 5–8 (California Housing) | `python case_studies/make_figures.py` | `case_studies/figures/` ([case_studies/README.md](case_studies/README.md)) |
| Figs. 9, 10 (Bike Sharing) | `python case_studies/make_figures.py` | `case_studies/figures/` |
| Figs. 3, 11, 12 (masked interaction) | `python synthetic/masked_interaction/make_figures.py` | `synthetic/masked_interaction/figures/` ([README](synthetic/masked_interaction/README.md)) |
| Fig. 13 and the SepALS numbers (App. I.3) | `python synthetic/masked_interaction/make_figure_sepals.py` | same directory |
| Fig. 14 (bimodal bagged backbones, App. I.4) | `python synthetic/bimodal/bimodal.py` | `synthetic/bimodal/figures/` |

Fig. 4 is a schematic of the fitting pipeline and has no data behind it.

The figure scripts load the fitted models shipped in the repository, so all
figures regenerate in a few minutes. The README in each directory lists the
commands for every figure and number, where each model comes from, and how to
refit it.

## Setup

```bash
bash environment/setup.sh          # Python 3.13 virtual environment .venv-bench
source .venv-bench/bin/activate
```

`requirements.txt` pins every package: TSL at commit
[`7a4e1e6`](https://github.com/jyliuu/TSL/tree/7a4e1e6af85d496952ba695aec0a387b249ebd68)
(`tsl_py`), SepALS at
[`2ce99ed`](https://github.com/jyliuu/sepals/tree/2ce99ed722766500b2e4b66ecbd620f278699140),
the TSL (1-product) package from `vendor/tsl-onetensor`, and the library
versions of the baselines. The Rust extensions build from source and need a
Rust toolchain, a C compiler and OpenBLAS; see
[environment/README.md](environment/README.md).

The paper's figures were drawn with matplotlib 3.10.0, the pinned version. The
benchmark ran on Linux x86_64; XGBoost and random forests draw their random
subsamples through the C++ standard library, so refit them on Linux to get the
recorded numbers.

## Layout

```
.
├── README.md
├── requirements.txt                 pinned dependencies
├── environment/                     system requirements and setup script
├── summary_interpretable_vs_blackbox.txt   full benchmark summary (regenerate_summary.py)
├── results/                         raw benchmark artifacts: one directory per (model column, dataset)
├── search_spaces/                   hyperparameter space of every model column (Tables 2–10)
├── tables/                          Tables 1 and 11 built from results/
├── scripts/
│   ├── make_tables.py               Tables 1 and 11 from results/
│   ├── regenerate_summary.py        summary_interpretable_vs_blackbox.txt from results/
│   ├── tune.py                      tune one (model, dataset) cell
│   ├── tune_all.sh                  tune.py over the 11 × 27 grid
│   ├── refit_cell.py                refit one recorded cell from its best parameters
│   ├── generate_cluster_config.py   one SLURM array task per (model, dataset, seed)
│   ├── run_cluster_experiment.py
│   └── submit_cluster_jobs.sh
├── case_studies/                    California Housing and Bike Sharing: data, models, figure scripts
├── synthetic/                       masked interaction (with SepALS) and bimodal backbones
└── vendor/tsl-onetensor/            TSL (1-product) package (tsl_onetensor.TSLOneTensorRegressor)
```

## Benchmark

### Protocol

Every recorded cell in `results/` follows the same protocol, which
`scripts/tune.py` implements:

1. Load the OpenML task's dataset with its default target. Categorical columns
   are encoded with `category_encoders.TargetEncoder` (default settings).
2. One outer split, `train_test_split(X, y, test_size=1.0 - 0.8, random_state=42)`.
3. Optuna `TPESampler(seed=42, multivariate=True, group=True)`, 200 trials,
   minimising the 10-fold cross-validated MSE on the training split, over the
   space in `search_spaces/<column>.json`.
4. Refit the best configuration on the training split; report the test RMSE.

The 27 datasets are the CTR 23 tasks with n × p ≤ 480,000 except Moneyball;
their OpenML task IDs are listed in `scripts/tune_all.sh`.

### Model columns

| `--model` | Paper column | Estimator | `results/` directory |
|---|---|---|---|
| `EBM` | EBM | `interpret.glassbox.ExplainableBoostingRegressor` | `interpretable/others/<ds>/ExplainableBoostingRegressor` |
| `LGBM_interp` | LGBM (interpretable) | `lightgbm.LGBMRegressor` | `interpretable/others/<ds>/LGBMRegressor` |
| `XGB_interp` | XGB (interpretable) | `xgboost.XGBRegressor` | `interpretable/others/<ds>/XGBRegressor` |
| `SepALS_r2` | SepALS (r ≤ 2) | `sepals.SeparatedALSRegressor` | `interpretable/sepals_r2/<ds>/SeparatedALSRegressor` |
| `SepALS_r10` | SepALS (r ≤ 10) | `sepals.SeparatedALSRegressor` | `interpretable/sepals_r10/<ds>/SeparatedALSRegressor` |
| `TSL_1product` | TSL (1-product) | `tsl_onetensor.TSLOneTensorRegressor` | `interpretable/tsl_1product/<ds>/TSLRegressorOneTensor` |
| `TSL_R2` | TSL (R ≤ 2) | `tsl_py.sklearn.TSLRegressor` | `interpretable/tsl_r2/<ds>/TSLRegressor` |
| `TSL_R10` | TSL (R ≤ 10) | `tsl_py.sklearn.TSLRegressor` | `interpretable/tsl_r10/<ds>/TSLRegressor` |
| `LGBM_bb` | LGBM (black-box) | `lightgbm.LGBMRegressor` | `blackbox/others/<ds>/LGBMRegressor` |
| `RF_bb` | RF (black-box) | `sklearn.ensemble.RandomForestRegressor` | `blackbox/others/<ds>/RandomForestRegressor` |
| `XGB_bb` | XGB (black-box) | `xgboost.XGBRegressor` | `blackbox/others/<ds>/XGBRegressor` |

`TSLRegressorOneTensor` is the class name under which the 1-product runs were
recorded; the vendored package provides it as `TSLOneTensorRegressor`.

### Contents of `results/`

Each `<dataset>/<ModelClass>/` directory holds

- `run_<id>_<dataset>_<ModelClass>.json`: the best trial of the study and the
  refit on the training split: `best_params`, `best_cv_score`, `test_mse`,
  `test_rmse`, the OpenML task, timestamps;
- `<dataset>_<ModelClass>.log`: the Optuna JournalStorage log (JSONL) with every
  trial's parameters, value and state. Open it with
  `optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))`.

Runs made with `tune.py` write `run_seed<seed>_…json` and
`<dataset>_<ModelClass>_seed<seed>.log`; `regenerate_summary.py` and
`make_tables.py` read both layouts. Fitted benchmark models are not shipped;
`refit_cell.py` rebuilds any of them from `best_params`.

### Regenerate the tables

```bash
python scripts/make_tables.py          # tables/ (standard library only)
python scripts/regenerate_summary.py   # summary_interpretable_vs_blackbox.txt, all 35 CTR 23 datasets
```

### Refit a benchmark model

```bash
python scripts/refit_cell.py --group interpretable/tsl_r2 --dataset socmob
python scripts/refit_cell.py --group blackbox/others --dataset socmob --model XGBRegressor
```

`refit_cell.py` fits the recorded best configuration on the training split and
prints its test RMSE next to the recorded one.

### Rerun the tuning

```bash
python scripts/tune.py --model TSL_R2 --task-id 361264      # socmob
bash scripts/tune_all.sh                                    # all 11 columns × 27 datasets
bash scripts/tune_all.sh XGB_bb                             # one column
```

A study resumes from its journal log, and finished result files are kept.
`--split-seeds 42 0 1 2` (or `SPLIT_SEEDS="42 0 1 2"` for `tune_all.sh`) tunes
on several outer splits; `regenerate_summary.py` then reports `mean ± SE`
over the seeds, with `SE = std(test MSE) / sqrt(n_seeds)`.

On a SLURM cluster, each (model, dataset, seed) is one array task:

```bash
python scripts/generate_cluster_config.py --split-seeds 42 --output cluster_config.json
CPUS=8 MEM=32G TIME=24:00:00 PARTITION=batch MAX_CONCURRENT=64 \
  bash scripts/submit_cluster_jobs.sh cluster_config.json results
python scripts/regenerate_summary.py --results-dir results
```

Without `--models` / `--task-ids`, `generate_cluster_config.py` enumerates all
models and all 35 CTR 23 datasets. Jobs are submitted with `--requeue`; a
preempted task resumes from its own journal log, and rerunning the submit
command resubmits only runs without a result file. Resources and the Python
interpreter are set through the environment variables `CPUS`, `MEM`, `TIME`,
`PARTITION`, `ACCOUNT` and `PYTHON`.

## Case studies and synthetic experiments

- [case_studies/README.md](case_studies/README.md): California Housing and
  Bike Sharing figures, where each shipped model comes from, and TSL refits
  from recorded hyperparameters.
- [synthetic/README.md](synthetic/README.md): the masked-interaction study
  (TSL, EBM, XGBoost, SepALS; figures, tuning, refit) and the bimodal-backbone
  example.

## Citation

```bibtex
@InProceedings{pmlr-v306-liu26aw,
  title     = {Beyond Additive Decompositions: Interpretability Through Separability},
  author    = {Liu, Jinyang and Hiabu, Munir},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {76490--76537},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/liu26aw.html}
}
```
