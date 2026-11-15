#!/bin/bash
# Submits the second round. Only calls sbatch; all work runs in the jobs.
S=stream/s9m/meta.json
B="--stream $S --nq 500 --threads 8 --qps-seconds 10 --build-threads 32"
sb() { n=$1; shift; sbatch -J episodic_$n "$@" | awk -v n=$n '{print n, $NF}'; }
# smoke tests of the new code on small nodes
SMK="-C cpu8mem64a -c 8 --mem=50000M -t 01:00:00"
sb smoke_fac $SMK run.slurm vldb/sysbench4.py --mode factory --stream $S --specs vldb/sp_smoke_fac.json --out vldb/v2_smoke_fac.json --limit 60000 --nq 100 --reps 1 --threads 4 --qps-seconds 3 --build-threads 8 --workdir vldb/idx9m/smoke
sb smoke_upd $SMK run.slurm vldb/sysbench4.py --mode update --stream $S --specs vldb/sp_smoke_upd.json --out vldb/v2_smoke_upd.json --limit 300000 --build-threads 8
# latency table, three independent runs per design, one machine type
for R in 1 2 3; do for K in exact sh64 sh256 sh1024 pq32 pq64 ivf hnsw; do
  sb lat_${K}_r$R run.slurm vldb/sysbench2.py --mode bench $B --reps 3 --specs vldb/sp_lat_$K.json --out vldb/v2_lat_${K}_r$R.json --workdir vldb/idx9m/lat_${K}_r$R
done; done
# parameter sweeps
for E in 16 32 128 256 512; do sb hnsw_ef$E run.slurm vldb/sysbench2.py --mode bench $B --reps 3 --specs vldb/sp_hnsw_ef$E.json --out vldb/v2_hnsw_ef$E.json --workdir vldb/idx9m/hnsw_ef$E; done
sb hnsw_m32 run.slurm vldb/sysbench2.py --mode bench $B --reps 3 --specs vldb/sp_hnsw_m32.json --out vldb/v2_hnsw_m32.json --workdir vldb/idx9m/hnsw_m32
sb ivf_sweep run.slurm vldb/sysbench2.py --mode bench $B --reps 3 --specs vldb/sp_ivf_sweep.json --out vldb/v2_ivf_sweep.json --workdir vldb/idx9m/ivf_sweep
# extra baselines
for F in opq sq; do sb fac_$F run.slurm vldb/sysbench4.py --mode factory $B --reps 3 --specs vldb/sp_$F.json --out vldb/v2_fac_$F.json --workdir vldb/idx9m/fac_$F; done
# update and delete cost, and fixed-size tenants: self-contained, on the b node type
NB="-C cpu32mem256b"
for U in a hnsw hnswlib; do sb upd_$U $NB run.slurm vldb/sysbench4.py --mode update --stream $S --specs vldb/sp_upd_$U.json --out vldb/v2_upd_$U.json --build-threads 32; done
for K in 1 2 4 8 16 32; do sb tenfix_k$K $NB run.slurm vldb/sysbench3.py --mode tenants --stream $S --specs vldb/specs_tenants3.json --out vldb/v2_tenfix_k$K.json --nq 500 --tenants $K --per-tenant 250000 --qps-seconds 30 --build-threads 32; done
