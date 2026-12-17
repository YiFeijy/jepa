#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
py=/home/data2/jiangyun/envs/Rdpy310/bin/python3
if [ "${1:-}" = joint ]; then
    shift
    set -o pipefail
    mkdir -p logs_bulk
    "$py" -u bulk_joint.py "$@" 2>&1 | tee -a logs_bulk/joint.log
    exit 0
fi
if [ "${1:-}" = all ]; then
    shift
    set -o pipefail
    mkdir -p logs_bulk
    "$py" -u bulk_all.py "$@" 2>&1 | tee -a logs_bulk/all.log
    exit 0
fi
if [ "${1:-}" = pairs ]; then
    shift
    set -o pipefail
    mkdir -p logs_bulk
    "$py" -u bulk_pairs.py "$@" 2>&1 | tee -a logs_bulk/pairs.log
    exit 0
fi
if [ "${1:-}" = bulk ]; then
    shift
    set -o pipefail
    mkdir -p logs_bulk
    "$py" -u bulk_train.py "$@" 2>&1 | tee -a logs_bulk/train.log
    exit 0
fi
if [ "${1:-}" = k4 ]; then
    shift
    set -o pipefail
    mkdir -p logs_kfunc
    "$py" -u ktrain.py "$@" 2>&1 | tee -a logs_kfunc/train.log
    exit 0
fi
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
