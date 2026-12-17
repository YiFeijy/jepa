#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
py=/home/data2/jiangyun/envs/Rdpy310/bin/python3
if [ "${1:-}" = smoke ]; then
    "$py" -u train.py --smoke 2>&1 | tee logs/smoke.log
    exit "${PIPESTATUS[0]}"
fi
set -o pipefail
if [ "${1:-}" = masked ]; then
    "$py" -u train.py --masked 2>&1 | tee -a logs/masked.log
    exit 0
fi
if [ "${1:-}" = controls ]; then
    "$py" -u train.py --controls --folds 0 1 2 3 4 2>&1 | tee -a logs/control.log
    exit 0
fi
"$py" -u train.py 2>&1 | tee -a logs/fit.log
"$py" -u train.py --controls --folds 0 1 2 3 4 2>&1 | tee -a logs/control.log
