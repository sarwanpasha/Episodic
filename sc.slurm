#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=240000M
#SBATCH -t 08:00:00
#SBATCH -o ./logs/%x_%j.log
# Temporary interpreter for ScaNN only; everything stays under sc_tmp/ and is removed afterwards.
# usage: sbatch sc.slurm <stream dir> <tag> [extra scann_bench.py arguments]
set -x
R="$SLURM_SUBMIT_DIR"
cd $R
T=$R/sc_tmp
export UV_CACHE_DIR=$T/cache UV_PYTHON_INSTALL_DIR=$T/python
if [ ! -x $T/env/bin/python ]; then
  mkdir -p $T/bin && cd $T/bin
  curl -LsS -o uv.tgz https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
  tar xzf uv.tgz --strip-components=1 && rm -f uv.tgz
  ./uv venv --python 3.11 $T/env && ./uv pip install --python $T/env/bin/python scann numpy
  cd $R
fi
$T/env/bin/python -c 'import scann, numpy, sys; print("SCANN_ENV_OK", sys.version_info[:2], numpy.__version__)'
hostname; nproc; free -g | head -2
S=$1; TAG=$2; shift 2
P=$T/prep_$TAG; mkdir -p $P
/usr/bin/python3 -c "
import sys, json, numpy as np
sys.path.insert(0, 'vldb')
from exp4 import load_queries
Q, G = load_queries('stream/$S/meta.json', 2000)
np.save('$P/q.npy', Q); json.dump([g.tolist() for g in G], open('$P/g.json', 'w')); print('PREP_OK', len(G))"
$T/env/bin/python vldb/scann_bench.py --meta stream/$S/meta.json --prep $P --out vldb/v4_scann_$TAG.json "$@"
echo RUN_EXIT=$?
