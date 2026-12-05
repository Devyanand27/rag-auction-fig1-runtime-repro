#!/bin/bash
# Full benchmark: sequential, single-threaded, one process per instance (an
# OOM kill then loses only that instance; it is logged as such).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
run() {  # n seed extra-args
  $PY bench.py "$1" "$2" $(($2+1)) "${@:3}" || echo "n=$1 s=$2 PROCESS_FAILED exit=$?"
}
for k in $(seq 0 49); do run 1000 $k --naive; done
for k in $(seq 0 49); do run 5000 $k --naive; done
for k in $(seq 0 49); do run 20000 $k; done
echo DONE
