#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o ./logs/%x_%j.log
# Temporary interpreter for DiskANN only; everything stays under dk_tmp/ and is removed afterwards.
set -x
cd "$SLURM_SUBMIT_DIR"
T=./dk_tmp
export UV_CACHE_DIR=$T/cache UV_PYTHON_INSTALL_DIR=$T/python
if [ ! -x $T/env/bin/python ]; then
  mkdir -p $T/bin && cd $T/bin
  curl -LsS -o uv.tgz https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz
  tar xzf uv.tgz --strip-components=1 && rm -f uv.tgz
  ./uv venv --python 3.11 $T/env && ./uv pip install --python $T/env/bin/python diskannpy 'numpy<2'
  cd "$SLURM_SUBMIT_DIR"
fi
$T/env/bin/python -c 'import diskannpy, numpy, sys; print("DISKANN_ENV_OK", sys.version_info[:2], numpy.__version__)'
hostname; nproc; free -g | head -2
for d in /scratch /local_scratch /mnt/nvme /mnt/local /local /nvme /tmp; do if [ -d $d ] && [ -w $d ]; then L=$d; break; fi; done
export DK_LOCAL=$L/episodic_dk_${SLURM_JOB_ID}
mkdir -p $DK_LOCAL; lsblk -o NAME,SIZE,MOUNTPOINT | head -12; df -h $L | tail -1; echo DK_LOCAL=$DK_LOCAL
/usr/bin/python3 -c "import json,numpy as np,os; d='stream/s9m'; g=np.load(d+'/q_gold_sess.npy',allow_pickle=True); json.dump([sorted(int(x) for x in np.asarray(v).tolist()) for v in g], open(d+'/q_gold.json','w')); print('GOLD_JSON_OK', len(g))"
timeout ${DK_TIMEOUT:-0} $T/env/bin/python vldb/diskann_bench.py "$@"
echo RUN_EXIT=$?
