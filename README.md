# Episodic

Benchmark code for vector indexes used as the retrieval layer of a long-term
agent memory. The scripts build a stream of about 9.09 million embedded events
(conversational turns plus MS MARCO passages), run 19 index designs over it,
and measure resident state, recall@10, overlap with the exact result, latency,
throughput, update rates, multi-tenant behavior, disk-resident operation, and
monthly cost.

Everything is plain Python on top of NumPy and FAISS. No part of the code
needs a GPU except the optional re-embedding of the MS MARCO passages.

## Quick start: minimal working example

The example needs only `numpy` and `faiss-cpu`, uses no external data, and
finishes in about a minute on a laptop.

```
pip install numpy faiss-cpu
python examples/minimal_example.py
```

It writes a synthetic stream of 50,000 events to `example_stream/` in the same
on-disk format the full benchmark uses, then prints one line per design:

```
design   recall@10   overlap   B/ev meas.   B/ev model    p50 ms
Exact        ...       1.000        512.0        512.0       ...
PQ-32        ...        ...          34.6         34.6       ...
IVF-PQ       ...        ...          43.3         43.3       ...
HNSW         ...        ...          ...         640.0       ...
```

`B/ev meas.` is the serialized index size divided by the number of events and
`B/ev model` is the closed form `b + S0/N` (see "State model" below). The two
agree for the flat, PQ and IVF-PQ designs; HNSW is a few bytes above its
simple formula because of upper-layer links.

The full design benchmark runs on the same synthetic stream:

```
python vldb/exp4.py --mode designs --meta example_stream/meta.json \
    --out example_stream/designs.json --nq 200 --nlist 64 --threads 4
```

This adds SQ8, OPQ, RaBitQ, IVF-RaBitQ and HNSW over quantized vectors, and
reports the paired McNemar test of every design against exact search.

## Requirements

Python 3.11 or later with the packages in `requirements.txt`
(`pip install -r requirements.txt`). Two designs need their own interpreter
because their wheels pin other versions; the SLURM wrappers create and use a
temporary environment for each:

| Design | Package | Wrapper |
|---|---|---|
| DiskANN | `diskannpy` (Python 3.11, `numpy<2`) | `dk.slurm` |
| ScaNN | `scann` (Python 3.11) | `sc.slurm` |

A node with 32 cores and 256 GB of memory is enough for every in-memory
experiment at 9.09 million events. The disk experiments need about 100 GB of
local NVMe.

All commands are run from the repository root. Paths are relative to it; set
`EPISODIC_ROOT` to use another location.

## Repository layout

| Path | Contents |
|---|---|
| `examples/minimal_example.py` | Self-contained example on synthetic data. |
| `vldb/sysbench.py` | Index wrappers (exact, sign codes, PQ, IVF-PQ, HNSW) and the closed-form state of each. |
| `vldb/sysbench2.py` | Footprint, recall, latency and throughput; ingest; PQ in memory with on-disk re-ranking. |
| `vldb/sysbench3.py` | Recall with Wilson intervals; many-tenant throughput. |
| `vldb/sysbench4.py` | OPQ and scalar quantization; inserts and deletes. |
| `vldb/exp4.py` | Overlap and paired tests for all designs; training-sample experiments; per-tenant stores against a shared filtered index. |
| `vldb/ivf_diag.py` | Where an inverted file loses the labeled events (list ranks, IVF-Flat, residual and non-residual codes, retraining). |
| `vldb/scann_bench.py`, `vldb/diskann_bench.py`, `vldb/ondisk_ivf.py` | ScaNN, DiskANN and on-disk IVF-PQ. |
| `vldb/upd_profile.py` | Per-insert latency of single appends. |
| `vldb/crossover.py`, `vldb/analysis.py` | Break-even stream lengths and the monthly cost model. |
| `vldb/embed_msmarco.py`, `vldb/build*.py`, `vldb/concat_shards.py` | Embedding and stream construction. |
| `vldb/make_specs.py` | Writes the JSON index specifications used by `sysbench*.py`. |
| `run.slurm`, `runmt.slurm`, `dk.slurm`, `sc.slurm` | SLURM wrappers (pinned threads, all threads, DiskANN, ScaNN). |
| `submit_v2.sh`, `submit_v3.sh`, `status.sh`, `summarize*.py` | Batch submission and result summaries. |

## Stream format

A stream is a directory with a `meta.json` that every script takes as
`--stream` or `--meta`:

| Key | Meaning |
|---|---|
| `N`, `D` | Number of events and embedding dimension. |
| `vectors` | Raw `N x D` float16 file; row `i` is event `i` in arrival order. |
| `ev_sess` | `.npy` int32 array with one label id per event (`-1` for unlabeled events). |
| `query_vectors` | `.npy` float16 array, one row per question. |
| `q_gold_sess` | `.npy` object array; entry `i` lists the label ids that answer question `i`. |

A question counts as answered at cutoff 10 if any of the 10 returned events
carries one of its label ids. `examples/minimal_example.py` shows how to write
these files.

## Data for the full benchmark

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
python vldb/make_specs.py               # index specification files
```

`build9m.py` expects the LongMemEval turn embeddings in `stream/lme_turn.npz`
(keys `vectors`, `ev_sess`, `query_vectors`, `q_gold_sess`), produced by
encoding every turn and question of LongMemEval-S with `all-mpnet-base-v2`
in the order of the released JSON file.

## Experiments

Every experiment is one Python call. `run.slurm` wraps a call for SLURM with
thread pinning (`sbatch run.slurm vldb/<script>.py <args>`); `runmt.slurm`
does the same without pinning. `submit_v2.sh` and `submit_v3.sh` submit the
earlier rounds; the `-C` node feature names in them are specific to the
cluster the experiments ran on and should be changed or removed. Results are
written as JSON under `vldb/`.

| Experiment | Script | Example arguments |
|---|---|---|
| Footprint, recall, latency, throughput | `vldb/sysbench2.py --mode bench` | `--stream stream/s9m/meta.json --specs vldb/sp_lat_pq32.json --out vldb/out.json --nq 500` |
| Recall with confidence intervals | `vldb/sysbench3.py --mode recall` | `--stream stream/s9m_locomo/meta.json --specs vldb/sp_rec_main.json --out vldb/out.json --nq 2000 --build-threads 32` |
| Recall at shorter streams | `vldb/sysbench3.py --mode recall` | `--limit 1000000` |
| Many tenants, equal content | `vldb/sysbench3.py --mode tenants` | `--tenants 8 --per-tenant 250000 --qps-seconds 30` |
| OPQ and scalar quantization | `vldb/sysbench4.py --mode factory` | `--specs vldb/sp_opq.json` |
| Inserts and deletes | `vldb/sysbench4.py --mode update` | `--specs vldb/sp_upd_a.json` |
| Single-insert latency | `vldb/upd_profile.py` | `--meta stream/s9m/meta.json --out vldb/out.json` |
| Break-even stream length | `vldb/crossover.py` | |
| Overlap, paired tests, RaBitQ, HNSW-SQ8 | `vldb/exp4.py --mode designs` | `--meta stream/s9m_locomo/meta.json --out vldb/out.json --nq 2000` |
| ScaNN | `vldb/scann_bench.py` via `sc.slurm` | `sbatch sc.slurm s9m_locomo locomo` |
| DiskANN | `vldb/diskann_bench.py` via `dk.slurm` | `--search-threads 4` |
| On-disk IVF-PQ | `vldb/ondisk_ivf.py` | `--stream stream/s9m/meta.json --out vldb/out.json` |
| PQ in memory, re-ranking from disk | `vldb/sysbench2.py --mode disk` | `--specs vldb/specs_disk.json` |
| Inverted-file diagnosis | `vldb/ivf_diag.py` | `--meta stream/s9m_locomo/meta.json --out vldb/out.json --nq 2000` |
| Training on a prefix and freezing | `vldb/exp4.py --mode train --set prefix` | `--meta stream/s9m_locomo/meta.json --lme-meta stream/s9m/meta.json --ms-meta stream/s9m_msdev_mpnet/meta.json --out vldb/out.json` |
| Share of target turns in the training sample | `vldb/exp4.py --mode train --set share` | same as above |
| Held-out conversational training data | `vldb/ivf_diag.py --only-front` | `--train-range 5882:252632` |
| Per-tenant stores and a shared filtered index | `vldb/exp4.py --mode tenant` | `--meta stream/s9m_locomo/meta.json --out vldb/out.json` |
| Cost model | `vldb/analysis.py` | reads the result files and writes `vldb/v2_analysis.json` |

Index specifications for `sysbench*.py` are JSON lists such as
`[{"type":"pq","P":64},{"type":"ivfpq","P":64,"nlist":4096,"nprobe":16}]`.

## State model

Every design keeps `S(N) = S0 + b*N` bytes resident for a stream of `N`
events, where `S0` is fixed state (projection matrices, codebooks, centroids)
and `b` is the per-event cost. The amortized footprint is `b + S0/N`, and
`N* = S0/b` is the stream length at which the fixed part equals the per-event
part. With dimension `D`:

| Design | `S0` (bytes) | `b` (bytes) |
|---|---|---|
| Exact, 32-bit floats | 0 | `4D` |
| Scalar quantization, 8 bits | `8D` | `D` |
| Sign codes, `m` bits | `4mD` | `m/8` |
| PQ, `P` bytes | `1024D` | `P` |
| OPQ, `P` bytes | `1024D + 4D^2` | `P` |
| IVF-PQ, `L` lists | `4LD + 1024D` | `P + 8` |
| HNSW, degree `M` | 0 | `4D + 8M` |
| RaBitQ | `4D` | `D/8 + 8` |

## Measurement conventions

- Recall is recall@10 in hit-rate form, with 95% Wilson score intervals.
- Overlap is the fraction of the 10 returned events that are in the exact
  top 10.
- Designs are compared with exact search by an exact two-sided McNemar test
  on per-question outcomes.
- Latency is measured with 1 thread, one query at a time; throughput with
  8 threads over 30 s.
- Random seeds are fixed in the scripts. Sign projections and multi-threaded
  HNSW construction still vary slightly between builds.

## License

MIT. See `LICENSE`.
