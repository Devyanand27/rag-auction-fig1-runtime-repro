#!/bin/bash
# Supplementary run, started after run_all.sh finishes (same conditions).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
# (originally waited for run_all.sh's PID here; run this after run_all.sh finishes)
for k in $(seq 0 49); do $PY supp.py 1000 $k $((k+1)) || echo "supp n=1000 s=$k FAILED"; done
for k in $(seq 0 49); do $PY supp.py 5000 $k $((k+1)) || echo "supp n=5000 s=$k FAILED"; done
for k in $(seq 0 49); do $PY supp.py 20000 $k $((k+1)) || echo "supp n=20000 s=$k FAILED"; done
for k in 0 1 2; do $PY supp.py 20000 $k $((k+1)) --naive || echo "supp naive n=20000 s=$k FAILED"; done
echo SUPP_DONE
