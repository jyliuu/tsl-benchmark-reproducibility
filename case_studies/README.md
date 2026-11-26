# Case studies: California Housing and Bike Sharing

Data, fitted models and plotting scripts for Figures 1, 2 and 5–10 of the
paper. The scripts are `tsl-py/examples/` from the TSL repository at commit
`7a4e1e6`, changed only to read and write paths in this directory. The TSL
models load with `tsl_py` from the same commit.

```
case_studies/
├── make_figures.py          renders every figure below into figures/
├── refit_tsl.py             refits a TSL model from its recorded hyperparameters
├── figures/                 the paper's figure files, under the paper's filenames
├── california/
│   ├── california.py        California figures (one TSL variant per run)
│   ├── data/44977_california_housing.csv
│   └── models/              tsl_interpretable.bin, tsl_blackbox.bin, ebm_model.pkl,
│                            xgb_model.json, xgb_model_interp.json,
│                            sepals_model.joblib (+ sepals_model.json)
└── bike_sharing/
    ├── bike_sharing.py      Bike Sharing figures
    ├── data/42712_Bike_Sharing_Demand.csv
    └── models/              tsl_model.bin, ebm_model.pkl
```

The `tsl_*.bin` files use TSL's legacy binary format, which `TSL.load` reads.

## Rendering the figures

```bash
python case_studies/make_figures.py
```

The script runs `california.py --variant interpretable`, `california.py
--variant blackbox` and `bike_sharing.py`, writing all their output to
`case_studies/_build/`, and then copies the files used in the paper to
`case_studies/figures/`. It takes about a minute and a half.

| Paper figure | File | Script and model |
|---|---|---|
| Fig. 1 (spatial backbone, 2D PD) | `spatial_backbone_stage{1,2}_interpretable.pdf`, `spatial_pd_stage{1,2}_interpretable.pdf` | `california.py --variant interpretable`; TSL R≤2 |
| Fig. 2 (1D PD comparison) | `pd_comparison_{latitude,longitude}_interpretable.pdf` | `california.py --variant interpretable`; TSL R≤2 stage 1, SepALS, EBM, XGBoost (both) |
| Fig. 5 (local explanations) | `local_interpretation_intercept_{desert,coastal}_blackbox.pdf` | `california.py --variant blackbox`; TSL R≤10, rows 2784 (desert) and 4556 (coastal) |
| Fig. 6 (PD difference, R≤10) | `pd_difference_plot_blackbox.pdf` | `california.py --variant blackbox` |
| Fig. 7 (PD difference, R≤2) | `pd_difference_plot_interpretable.pdf` | `california.py --variant interpretable` |
| Fig. 8 (feature importance) | `feature_importance_blackbox.pdf` | `california.py --variant blackbox` |
| Fig. 9 (Bike Sharing PD difference) | `bike_sharing_pd_difference_plot.pdf` | `bike_sharing.py` (written as `pd_difference_plot.pdf`) |
| Fig. 10 (hour × workingday 2D PD) | `pd_hour_workingday_{tsl,ebm}.pdf` | `bike_sharing.py` |

Besides `tsl_py`, the scripts use `interpret`, `xgboost`, `sepals`, `cartopy`
and `joblib`.

The paper's figures were drawn with matplotlib 3.10.0.

## Data

`california/data/44977_california_housing.csv` is OpenML dataset 44977, the
dataset of benchmark task 361255. It has no header; the columns are
`longitude, latitude, housing_median_age, total_rooms, total_bedrooms,
population, households, median_income, median_house_value`, matching the
OpenML parquet. The scripts expect longitude first.

`bike_sharing/data/42712_Bike_Sharing_Demand.csv` is OpenML dataset 42712, with
no header and the columns `year, month, hour, weekday, temp, feel_temp,
humidity, windspeed, holiday, workingday, season, weather, count`. The
categorical `season` and `weather` columns are target-encoded.

## Models

The California models come from the benchmark (`results/`), whose split is
`train_test_split(X, y, test_size=1.0 - 0.8, random_state=42)`:

- `tsl_interpretable.bin` and `tsl_blackbox.bin` are the TSL (R ≤ 2) and
  TSL (R ≤ 10) benchmark models for `california_housing`;
- `ebm_model.pkl` is the EBM benchmark model;
- `sepals_model.joblib` is the SepALS (r ≤ 10) benchmark configuration fit on
  the training split (`sepals_model.json` holds its parameters);
- `xgb_model.json` and `xgb_model_interp.json` use the best parameters of the
  black-box and interpretable XGBoost columns, fit on all 20,640 rows. They
  only supply the reference curves in Figure 2.

The Bike Sharing models were tuned separately and fit on the 70% part of a
70/15/15 split (`train_test_split(test_size=0.3, random_state=42)`, then
`test_size=0.5`). `tsl_model.bin` is a 2-stage TSL model with the
hyperparameters `BIKE_PARAMS` in `refit_tsl.py` and `seed=42`. `ebm_model.pkl`
is an EBM with `learning_rate=0.0493, max_bins=197, min_samples_leaf=175,
max_rounds=484, outer_bags=10, smoothing_rounds=285, interactions=20,
max_interaction_bins=62, random_state=42`.

## Refitting a TSL model

```bash
python case_studies/refit_tsl.py california-r2  --out california_r2_refit.bin
python case_studies/refit_tsl.py california-r10 --out california_r10_refit.bin
python case_studies/refit_tsl.py bike           --out bike_refit.bin
```

`california-r2` and `california-r10` read `best_params` from the benchmark
record and fit `TSLRegressor(seed=42, **best_params)` on the benchmark training
split; `bike` fits `BIKE_PARAMS` on the 70% part. Each run saves the model and
prints its test RMSE next to the shipped model's, together with the largest
difference between their predictions. To draw the California R≤2 figures from
a refit model:

```bash
python case_studies/make_figures.py --california-interpretable-model california_r2_refit.bin \
    --build /tmp/cs_refit/_build --out /tmp/cs_refit/figures
```

The fit takes about 15 s for `california-r2`, 4 min for `california-r10` and
1 min for `bike` with four threads. TSL fits do not depend on the number of
threads. The California models were fit on Linux x86_64; the least-squares
rescaling after the first stage is close to singular, so a refit on another
platform can drift from the shipped model in the second stage. The figures in
the paper are drawn from the shipped models.
