# tsl-onetensor

The TSL (1-product) ablation used in the benchmark (`tsl_1product` in
`results/`). Each boosting stage is a single rank-1 product of univariate
piecewise-constant functions with unconstrained signs, fitted on the current
residuals. Full TSL models each stage as the ordered difference of two
non-negative products.

The code is the research implementation at commit `039c2dd` (1 May 2026),
vendored here so the benchmark numbers can be reproduced exactly.

## Layout

```
tsl-onetensor/
├── Cargo.toml, Cargo.lock    Cargo workspace; the root crate is the Rust core (`tsl_onetensor`)
├── src/                      Rust core
├── pyproject.toml            maturin build of the Python package
└── tsl-onetensor-py/         PyO3 bindings (`tsl_onetensor._tsl_onetensor`) and the
                              Python package `tsl_onetensor`
```

`Cargo.lock` pins every dependency version used for the benchmark runs.

## Requirements

- A recent stable Rust toolchain (tested with Rust 1.100 on macOS arm64).
- A C compiler (SQLite is compiled from source for the optional split logging).
- OpenBLAS. The core links it through `ndarray-linalg` with the
  `openblas-system` feature, so the system library must be installed:
  - macOS: `brew install openblas`. The build first asks `pkg-config` for
    `openblas`; if that fails it falls back to `brew --prefix openblas` (and
    `brew --prefix libomp`) and links against `<prefix>/lib`. Homebrew's
    OpenBLAS is keg-only, so the fallback is what normally applies; `brew` must
    be on `PATH` during the build. No extra environment variables are needed.
  - Debian/Ubuntu: `apt install libopenblas-dev libssl-dev pkg-config`. The
    build finds OpenBLAS through `pkg-config`; the OpenBLAS build helper links
    OpenSSL.
- Python 3.9+ with `numpy` and `scikit-learn`.

## Install

From the root of the reproducibility bundle:

```bash
pip install ./vendor/tsl-onetensor
```

or, for an editable build inside an activated virtual environment:

```bash
cd vendor/tsl-onetensor
maturin develop --release
```

The wheel links to the system OpenBLAS and is meant for local installation;
`auditwheel = "skip"` in `pyproject.toml` keeps maturin from trying to bundle
OpenBLAS and its Fortran runtime into the wheel.

## Usage

`TSLOneTensorRegressor` is a scikit-learn estimator. Its constructor
parameters match the `best_params` stored in the benchmark JSON files, so a
tuned configuration can be restored with `set_params`.

```python
import numpy as np
from tsl_onetensor import TSLOneTensorRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(600, 6))
y = np.sin(np.pi * X[:, 0] * X[:, 1]) + X[:, 2] ** 2 + 0.3 * rng.standard_normal(600)

model = TSLOneTensorRegressor(
    epochs=3, n_trees=50, n_iter=60, decay=0.25, alpha=0.06, split_try=2,
    colsample_bytree=0.6, min_interval_samples=4, similarity_threshold=0.9,
    bagged=True, verbosity=0,
)
model.fit(X[:450], y[:450])
print(model.score(X[450:], y[450:]))  # held-out R^2, about 0.62
```

Fits are deterministic for a given `seed`. Set `RAYON_NUM_THREADS` to control
the number of threads used to fit the bagged grids.

## License

Apache-2.0; see `LICENSE`.
