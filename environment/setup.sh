#!/usr/bin/env bash
# Create a virtual environment with the pinned benchmark dependencies.
#
#   bash environment/setup.sh            # creates .venv-bench in the bundle root
#   VENV=/path/to/venv bash environment/setup.sh
#
# Needs Python 3.13, a recent stable Rust toolchain (cargo on PATH), a C
# compiler and OpenBLAS (see environment/README.md).

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3.13}"
VENV="${VENV:-.venv-bench}"

# The Rust extensions link the system OpenBLAS; build wheels for local use
# without bundling it (maturin's wheel repair cannot relocate it on macOS).
export MATURIN_PEP517_ARGS="${MATURIN_PEP517_ARGS:---auditwheel skip}"

"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r requirements.txt

"$VENV/bin/python" - <<'PY'
import importlib
from importlib.metadata import version
for mod, dist in [("tsl_py", "tsl_py"), ("tsl_onetensor", "tsl-onetensor"),
                  ("sepals", "sepals"), ("xgboost", "xgboost"), ("lightgbm", "lightgbm"),
                  ("interpret", "interpret"), ("sklearn", "scikit-learn"),
                  ("optuna", "optuna"), ("openml", "openml"),
                  ("category_encoders", "category_encoders")]:
    importlib.import_module(mod)
    print(f"{dist:18s} {version(dist)}")
PY
