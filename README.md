# Episodic

Benchmark code for vector indexes used as the retrieval layer of a long-term
agent memory. The scripts build a stream of about 9.09 million embedded events
(conversational turns plus MS MARCO passages), run 15 index designs over it,
and measure resident state, recall@10, latency, throughput, update rates,
multi-tenant behavior, disk-resident operation, and monthly cost.

## Requirements

Python 3.11 or later with the packages in `requirements.txt`. DiskANN needs
`diskannpy`, which requires Python 3.11 and `numpy<2`; `dk.slurm` creates a
separate interpreter for it. All experiments run on CPU. A node with 32 cores
and 256 GB of memory is enough for every in-memory experiment; the disk
experiments need about 100 GB of local NVMe. Embedding the MS MARCO passages
is the only step that benefits from a GPU.

All commands are run from the repository root. Paths are relative to it.

## Data

| Source | Used for | Where to get it |
|---|---|---|
| LongMemEval-S | 246,750 turns, 500 questions | https://github.com/xiaowu0162/LongMemEval |
| LoCoMo | 5,882 turns, 1,977 questions | https://github.com/snap-research/locomo (`data/locomo10.json`) |
| MS MARCO passages | 8,841,823 passages, dev queries, qrels | https://microsoft.github.io/msmarco/ |

Place `locomo10.json` in `data/` and `collection.tsv` in `data/msmarco/`.
The MS MARCO dev queries and labels are downloaded by `build_qsets.py`.

## Building the streams

```
python vldb/embed_msmarco.py            # passage embeddings, 18 shards
python vldb/build9m.py                  # stream/s9m: LongMemEval turns + passages
python vldb/build_bge9m.py              # stream/s9m_bge: same stream, second encoder
python vldb/build_locomo9m.py           # stream/s9m_locomo: LoCoMo turns in front
python vldb/build_qsets.py --what locomo --enc bge
python vldb/build_qsets.py --what msdev --enc mpnet
python vldb/build_qsets.py --what msdev --enc bge
```

`build9m.py` expects the LongMemEval turn embeddings in `stream/lme_turn.npz`
(keys `vectors`, `ev_sess`, `query_vectors`, `q_gold_sess`), produced by
encoding every turn and question with `all-mpnet-base-v2`. Each stream is a
directory with a float16 vector file and a `meta.json` that the benchmark
scripts take as `--stream` or `--meta`.

## Experiments

Every experiment is one Python call. `run.slurm` wraps a call for SLURM with
thread pinning (`sbatch run.slurm vldb/<script>.py <args>`); `runmt.slurm`
does the same without pinning. `submit_v2.sh` and `submit_v3.sh` submit the
full set; the `-C` node feature names in them are specific to the cluster the
experiments ran on and should be changed or removed. Results are written as
JSON under `vldb/`.

| Experiment | Script | Example |
|---|---|---|
| Footprint, recall, latency, throughput | `vldb/sysbench2.py --mode bench` | `--stream stream/s9m/meta.json --specs vldb/sp_lat_pq32.json --out vldb/out.json --nq 500` |
| Recall with confidence intervals | `vldb/sysbench3.py --mode recall` | `--stream stream/s9m_locomo/meta.json --specs vldb/sp_rec_main.json --out vldb/out.json --nq 2000 --build-threads 32` |
| Recall at shorter streams | `vldb/sysbench3.py --mode recall --limit N` | `--limit 1000000` |
| Many tenants | `vldb/sysbench3.py --mode tenants` | `--tenants 8 --per-tenant 250000 --qps-seconds 30` |
| OPQ and scalar quantization | `vldb/sysbench4.py --mode factory` | `--specs vldb/sp_opq.json` |
| Inserts and deletes | `vldb/sysbench4.py --mode update` | `--specs vldb/sp_upd_a.json` |
| Single-insert latency | `vldb/upd_profile.py` | `--meta stream/s9m/meta.json --out vldb/out.json` |
| Break-even stream length | `vldb/crossover.py` | |
| DiskANN | `vldb/diskann_bench.py` via `dk.slurm` | `--search-threads 4` |
| On-disk IVF-PQ | `vldb/ondisk_ivf.py` | |
| PQ in memory with on-disk re-ranking | `vldb/sysbench2.py --mode disk` | `--specs vldb/specs_disk.json` |
| Inverted-file diagnosis | `vldb/ivf_diag.py` | `--meta stream/s9m_locomo/meta.json --out vldb/out.json --nq 2000` |
| Held-out retraining | `vldb/ivf_diag.py --only-front --train-range LO:HI` | `--train-range 5882:252632` |
| Cost model | `vldb/analysis.py` | reads the result files and writes `vldb/v2_analysis.json` |

Index specifications are the JSON files `vldb/sp_*.json` and
`vldb/specs_*.json`, written by `python vldb/make_specs.py`. Each is a list such as
`[{"type":"pq","P":64},{"type":"ivfpq","P":64,"nlist":4096,"nprobe":16}]`.

## Notes

- Recall is recall@10 in hit-rate form: a question counts as answered if any
  of the 10 returned events is labeled relevant. Intervals are 95% Wilson
  score intervals.
- Latency is measured with 1 thread; throughput with 8 threads over 30 s.
- Random seeds are fixed in the scripts. Sign projections and HNSW
  construction still vary slightly between builds.

## License

MIT. See `LICENSE`.
