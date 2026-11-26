# Synthetic masked interaction (paper Sec. 7.2, App. G, App. I.3)

Data-generating process (`dgp.py`):

$X_1 \sim N(0, 1)$, $X_2 \sim N(-1, 1.5^2)$, $X_3 \sim N(-1, 0.8^2)$,
$Y = X_1^2 X_2 (1 + X_3) + \varepsilon$, $\varepsilon \sim N(0, 0.25^2)$.

Since $E[1 + X_3] = 0$, the first-order partial dependence of $x_1$ vanishes
although $x_1$ drives the response through its interactions.

```
masked_interaction/
├── dgp.py                 make_dataset(n, seed, ...): the DGP above
├── make_figures.py        Figs. 3, 11, 12 from the TSL / EBM / XGBoost models
├── make_figure_sepals.py  Fig. 13 and the SepALS numbers from the SepALS model
├── tune.py                Optuna tuning of TSL / EBM / XGBoost (protocol of App. G)
├── refit.py               refit of the best configurations on 100,000 fresh samples
├── tune_sepals.py         Optuna tuning of SepALS (protocol of App. I.3)
├── best_params.json       configurations and training samples of the shipped models
├── models/                shipped fitted models (inputs of the figure scripts)
│   ├── tsl_model.bin          TSL, legacy binary format (loads with tsl_py.TSL.load)
│   ├── ebm_model.pkl          ExplainableBoostingRegressor (joblib)
│   ├── xgb_model.json         XGBoost booster
│   ├── sepals_model.joblib    SeparatedALSRegressor (joblib)
│   └── sepals_metadata.json   SepALS tuning result
└── figures/               output of make_figures.py and make_figure_sepals.py
```

All commands run from this directory with the repository's Python environment
(`tsl_py` from TSL commit 7a4e1e6, `interpret`, `xgboost`, `sepals`, `optuna`).
Set `RAYON_NUM_THREADS` to bound the threads TSL uses.

## Paper figures and numbers

| Paper | Command | Output (`figures/`) |
|---|---|---|
| Fig. 3, left: 1D PD of $x_1$, TSL / EBM / XGBoost | `python make_figures.py` | `pd_x1_all_models.pdf` |
| Fig. 3: stage-1 $\mathrm{PD}_{\pm,j}$ with $C_+, C_-$ in the titles | `python make_figures.py` | `pd_difference_plot_x1.pdf`, `pd_difference_plot_x2.pdf`, `pd_difference_plot_x3.pdf` |
| Fig. 11: ICE curves of $x_1$ | `python make_figures.py` | `ice_x1_tsl.pdf`, `ice_x1_ebm.pdf`, `ice_x1_xgboost.pdf` |
| Fig. 12: $\mathrm{PD}_{\pm,j}$, both TSL stages | `python make_figures.py` | `synthetic_pd_difference_plot.pdf` |
| Stage-1 constants: $C_+ = 0.6835$, $C_- = 0.7121$ ($x_1$); $0.5607$, $0.5881$ ($x_2$); $0.3289$, $0.1747$ ($x_3$) | `python make_figures.py` | `figure_numbers.json` (`constants_by_stage`) |
| Fig. 13: SepALS factors $g_j^{(1)}$ | `python make_figure_sepals.py` | `figure_3_1_factor_values_sepals.pdf` |
| SepALS: $r = 1$, degree 2, $s_1 \approx -11.84$, test RMSE $0.2612$, $g_1 \approx -0.57\,x_1^2$, $g_2 \approx -0.45\,x_2$, $g_3 \approx -0.33\,(1 + x_3)$ | `python make_figure_sepals.py` | printed; `models/sepals_metadata.json` |

`make_figures.py` evaluates PD and ICE on a 4,000-point background sample from
the DGP (seed 0). `make_figure_sepals.py` draws the factor curves over the
range of a 50,000-point sample from the distribution the SepALS model was fit
on (`best_params.json`, `sepals.test_data`).

The paper's figures were drawn with matplotlib 3.10.0.

## Hyperparameter search and refit

`tune.py` runs the protocol of App. G for one model:

- Optuna TPE (multivariate, seed 42), 20,000 trials (`--n-trials`);
- each trial fits on a fresh 10,000-point sample (seed 42 + 10,000 + trial
  number) and is scored by the MSE on one independent 50,000-point sample
  (seed 42 + 1,000);
- search spaces: TSL ($R \le 2$) Table 2 with 200 bagged grids, EBM Table 9,
  XGBoost Table 5 with `max_depth = 3` and `n_estimators` in [10, 100].

The study is an Optuna journal log in `tuning/<model>/optuna_study.log`
(resumable); `tuning/<model>/best.json` holds the best trial.

```sh
python tune.py --model tsl          # also: ebm, xgboost
python refit.py --model tsl --params tuning/tsl/best.json --out models_refit
python make_figures.py --models-dir models_refit --out figures_refit   # needs all three models
```

`refit.py` fits on `make_dataset(100000, seed=42)` and saves the model in the
format of `models/`. Without `--params` it uses `best_params.json`, the
configurations of the shipped models. The XGBoost model was fit with xgboost
2.1.3; other versions draw its row and column subsamples differently. The TSL
fit takes about 100 s with four threads.

`tune_sepals.py` runs the SepALS protocol of App. I.3: Optuna TPE (seed 42),
200 trials, 10-fold CV MSE on a 10,000-point sample, rank $\le 2$, monomial
basis. The shipped SepALS model comes from this command with optuna 4.8.0
(about 1 min):

```sh
python tune_sepals.py --std-x2 2 --std-x3 3 --out tuning/sepals
python make_figure_sepals.py --model-path tuning/sepals/sepals_model.joblib --out figures_refit
```

The TPE trajectory depends on the optuna version. Refitting the stored
configuration (`best_params.json`, `sepals`) gives the shipped model with any
version.
