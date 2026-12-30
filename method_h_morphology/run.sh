#!/bin/bash
# CPU steps of Method H: method_h_morphology/run.sh <module> [arguments]
# Keep freed memory inside the process. Without this, the large temporary arrays cause constant page faults and
# TLB shootdowns, and most of the run is kernel time. It changes speed only, never a result.
cd "$(dirname "$0")/.." || exit 1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 MALLOC_TOP_PAD_=500000000
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "${ARBORST_PYTHON:-python}" -m "method_h_morphology.$1" "${@:2}"
