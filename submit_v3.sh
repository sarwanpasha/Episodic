#!/bin/bash
# Third round: further query sets and the IVF diagnosis. Only calls sbatch.
cd "$(dirname "$0")"
F='cpu32mem256a|cpu32mem256b'
sb() { n=$1; dep=$2; shift 2; a=(); [ -n "$dep" ] && a=(--dependency=afterok:$dep); sbatch --parsable -J episodic_$n -C "$F" "${a[@]}" "$@"; }
rec() { s=$1; tag=$2; dep=$3
  sb ${tag}_rec_main "$dep" run.slurm vldb/sysbench3.py --mode recall --stream stream/$s/meta.json --specs vldb/sp_rec_main.json --out vldb/v3_${tag}_rec_main.json --nq 2000 --build-threads 32
  sb ${tag}_rec_sh "$dep" run.slurm vldb/sysbench3.py --mode recall --stream stream/$s/meta.json --specs vldb/sp_rec_sh.json --out vldb/v3_${tag}_rec_sh.json --nq 2000 --build-threads 32
}
diag() { sb ${2}_diag "$3" runmt.slurm vldb/ivf_diag.py --meta stream/$1/meta.json --out vldb/v3_${2}_diag.json --nq 2000; }
B1=$(sb q_locomo_bge "" runmt.slurm vldb/build_qsets.py --what locomo --enc bge)
B2=$(sb q_msdev_mpnet "" runmt.slurm vldb/build_qsets.py --what msdev --enc mpnet)
B3=$(sb q_msdev_bge "" runmt.slurm vldb/build_qsets.py --what msdev --enc bge)
echo builds $B1 $B2 $B3
rec s9m_locomo_bge locbge $B1
rec s9m_msdev_mpnet msdev $B2
rec s9m_msdev_bge msdevbge $B3
diag s9m_locomo locomo ""
diag s9m lme ""
diag s9m_msdev_mpnet msdev $B2
diag s9m_locomo_bge locbge $B1
diag s9m_msdev_bge msdevbge $B3
