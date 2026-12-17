#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py="${PYTHON:-/home/data2/jiangyun/envs/Rdpy310/bin/python3}"
mkdir -p out_query logs_query
if [[ ${1:-} == sweep ]]; then
  "$py" -Bu query_sweep.py 2>&1 | tee logs_query/sweep.log
  exit 0
fi
if [[ ${1:-} == coverage ]]; then
  "$py" -Bu query_coverage.py 2>&1 | tee logs_query/coverage.log
  exit 0
fi
if [[ ${1:-} == warm ]]; then
  "$py" -Bu query_warm.py 2>&1 | tee logs_query/warm.log
  exit 0
fi
if [[ ${1:-} == hidden ]]; then
  shift
  "$py" -Bu query_hidden.py "$@" 2>&1 | tee logs_query/hidden.log
  exit 0
fi
if [[ ${1:-} == bank ]]; then
  "$py" -Bu query_bank.py 2>&1 | tee logs_query/bank.log
else
  "$py" -Bu query_train.py "$@" 2>&1 | tee -a logs_query/train.log
fi
