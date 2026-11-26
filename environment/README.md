# Environment

Everything the benchmark scripts need is pinned in `../requirements.txt`.

## System requirements

- Python 3.13 (the benchmark runs used Python 3.13 on Linux x86_64).
- A recent stable Rust toolchain (`cargo` on `PATH`) and a C compiler:
  `tsl_py` and `tsl-onetensor` are Rust extensions built from source during
  `pip install`.
- OpenBLAS. Both Rust extensions link the system OpenBLAS through
  `ndarray-linalg` (`openblas-system`):
  - macOS: `brew install openblas` (found through `brew --prefix openblas`;
    `brew` must be on `PATH` during the build).
  - Debian/Ubuntu: `apt install libopenblas-dev libssl-dev pkg-config` (the
    OpenBLAS build helper links OpenSSL).

## Setup

```bash
bash environment/setup.sh                 # creates .venv-bench and installs requirements.txt
source .venv-bench/bin/activate
```

or, in an existing Python 3.13 environment, from the bundle root:

```bash
MATURIN_PEP517_ARGS="--auditwheel skip" pip install -r requirements.txt
```

`--auditwheel skip` builds the Rust extensions against the system OpenBLAS
without trying to bundle it into the wheel (on macOS the bundling step fails
for Homebrew's OpenBLAS). The last line of `requirements.txt` installs
`./vendor/tsl-onetensor`.

## Pinned packages

| Package | Version | Used for |
|---|---|---|
| `tsl_py` | github.com/jyliuu/TSL @ `7a4e1e6` (`tsl-py/`) | TSL (R ≤ 2), TSL (R ≤ 10): `tsl_py.sklearn.TSLRegressor` |
| `tsl-onetensor` | `vendor/tsl-onetensor` | TSL (1-product): `tsl_onetensor.TSLOneTensorRegressor` |
| `sepals` | github.com/jyliuu/sepals @ `2ce99ed` | SepALS (r ≤ 2, r ≤ 10): `sepals.SeparatedALSRegressor` |
| `xgboost` | 2.1.3 | XGB (interpretable and black-box) |
| `lightgbm` | 4.6.0 | LGBM (interpretable and black-box) |
| `interpret` | 0.7.8 | EBM |
| `scikit-learn` | 1.8.0 | random forest, splits, cross-validation |
| `optuna` | 4.8.0 | TPE search |
| `category_encoders` | 2.9.0 | target encoding of categorical columns |
| `openml` | 0.15.1 | dataset download |
| `numpy` / `scipy` / `pandas` / `joblib` | 2.4.1 / 1.17.0 / 2.3.3 / 1.5.3 | |
| `matplotlib` | 3.10.0 | figures |

The library versions of the original cluster environment were not recorded;
the pins above are the versions we used to rebuild the results. Optuna's TPE
sampler changed in 5.0, so the search needs optuna 4.x to follow the logged
trials. XGBoost and random forests draw random subsamples through the C++
standard library, so their refits depend on the platform; the benchmark ran on
Linux.

## Threads

Fits of the TSL models are independent of the thread count. Set
`RAYON_NUM_THREADS` to bound the threads used to fit the bagged grids.
