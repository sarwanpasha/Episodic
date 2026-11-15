#!/usr/bin/env python3
"""Writes the index specification files used by the benchmark scripts."""
import json, os

SPECS = {
    "sp_bge_bench.json": [{"type": "pq", "P": 32}, {"type": "pq", "P": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "hnsw", "M": 16}],
    "sp_hnsw_ef128.json": [{"type": "hnsw", "M": 16, "ef": 128}],
    "sp_hnsw_ef16.json": [{"type": "hnsw", "M": 16, "ef": 16}],
    "sp_hnsw_ef256.json": [{"type": "hnsw", "M": 16, "ef": 256}],
    "sp_hnsw_ef32.json": [{"type": "hnsw", "M": 16, "ef": 32}],
    "sp_hnsw_ef512.json": [{"type": "hnsw", "M": 16, "ef": 512}],
    "sp_hnsw_m32.json": [{"type": "hnsw", "M": 32, "ef": 64}],
    "sp_ivf_sweep.json": [{"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 1}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 4}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 256}, {"type": "ivfpq", "P": 64, "nlist": 16384, "nprobe": 16}, {"type": "ivfpq", "P": 64, "nlist": 16384, "nprobe": 64}],
    "sp_lat_exact.json": [{"type": "exact", "dtype": "float32"}],
    "sp_lat_hnsw.json": [{"type": "hnsw", "M": 16}],
    "sp_lat_ivf.json": [{"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}],
    "sp_lat_pq32.json": [{"type": "pq", "P": 32}],
    "sp_lat_pq64.json": [{"type": "pq", "P": 64}],
    "sp_lat_sh1024.json": [{"type": "simhash", "nbits": 1024}],
    "sp_lat_sh256.json": [{"type": "simhash", "nbits": 256}],
    "sp_lat_sh64.json": [{"type": "simhash", "nbits": 64}],
    "sp_locomo_sweep.json": [{"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 1}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 4}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 256}, {"type": "hnsw", "M": 16, "ef": 256}],
    "sp_opq.json": [{"name": "opq32", "family": "opq", "P": 32, "factory": "OPQ32,PQ32"}, {"name": "opq64", "family": "opq", "P": 64, "factory": "OPQ64,PQ64"}],
    "sp_rec_main.json": [{"type": "exact", "dtype": "float32"}, {"type": "pq", "P": 32}, {"type": "pq", "P": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "hnsw", "M": 16}],
    "sp_rec_sh.json": [{"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}],
    "sp_smoke_fac.json": [{"name": "opq32", "family": "opq", "P": 32, "factory": "OPQ32,PQ32"}, {"name": "sq8", "family": "sq", "bits": 8, "factory": "SQ8"}],
    "sp_smoke_upd.json": [{"kind": "flat"}, {"kind": "sq8"}, {"kind": "pq32"}, {"kind": "hnsw"}, {"kind": "hnswlib"}],
    "sp_sq.json": [{"name": "sq8", "family": "sq", "bits": 8, "factory": "SQ8"}, {"name": "sq4", "family": "sq", "bits": 4, "factory": "SQ4"}],
    "sp_upd_a.json": [{"kind": "flat"}, {"kind": "sq8"}, {"kind": "pq32"}, {"kind": "ivfpq"}],
    "sp_upd_hnsw.json": [{"kind": "hnsw"}],
    "sp_upd_hnswlib.json": [{"kind": "hnswlib"}],
    "specs_9m_hnsw.json": [{"type": "hnsw", "M": 16}, {"type": "hnswlib", "M": 16}],
    "specs_9m_hnswf.json": [{"type": "hnsw", "M": 16}],
    "specs_9m_hnswlib.json": [{"type": "hnswlib", "M": 16}],
    "specs_9m_ivf.json": [{"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 64}],
    "specs_9m_pq.json": [{"type": "pq", "P": 32}, {"type": "pq", "P": 64}],
    "specs_9m_pq32.json": [{"type": "pq", "P": 32}],
    "specs_9m_pq64.json": [{"type": "pq", "P": 64}],
    "specs_9m_sh.json": [{"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}],
    "specs_9m_sh1024.json": [{"type": "simhash", "nbits": 1024}],
    "specs_a.json": [{"type": "exact", "dtype": "float32"}, {"type": "exact", "dtype": "float16"}, {"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}, {"type": "pq", "P": 32}, {"type": "pq", "P": 64}],
    "specs_b.json": [{"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 64}, {"type": "hnsw", "M": 16}, {"type": "hnsw", "M": 32}, {"type": "hnswlib", "M": 16}],
    "specs_disk.json": [{"P": 32, "rerank": 100}, {"P": 32, "rerank": 1000}, {"P": 64, "rerank": 100}, {"P": 64, "rerank": 1000}],
    "specs_exact.json": [{"type": "exact", "dtype": "float32"}],
    "specs_ingest.json": [{"type": "exact", "dtype": "float16"}, {"type": "simhash", "nbits": 256}, {"type": "pq", "P": 64}, {"type": "hnsw", "M": 16}],
    "specs_ingest9m.json": [{"type": "exact", "dtype": "float16"}, {"type": "simhash", "nbits": 256}, {"type": "pq", "P": 64}],
    "specs_main.json": [{"type": "exact", "dtype": "float32"}, {"type": "exact", "dtype": "float16"}, {"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}, {"type": "pq", "P": 32}, {"type": "pq", "P": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 64}, {"type": "hnsw", "M": 16}, {"type": "hnsw", "M": 32}, {"type": "hnswlib", "M": 16}],
    "specs_rec9m_d.json": [{"type": "exact", "dtype": "float32"}, {"type": "hnsw", "M": 16}],
    "specs_rec_a.json": [{"type": "pq", "P": 32}, {"type": "pq", "P": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}],
    "specs_rec_all.json": [{"type": "exact", "dtype": "float32"}, {"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}, {"type": "pq", "P": 32}, {"type": "pq", "P": 64}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "hnsw", "M": 16}],
    "specs_rec_b.json": [{"type": "simhash", "nbits": 64}, {"type": "simhash", "nbits": 256}, {"type": "simhash", "nbits": 1024}],
    "specs_rec_c.json": [{"type": "hnsw", "M": 16}],
    "specs_tenants.json": [{"type": "pq", "P": 32}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}],
    "specs_tenants3.json": [{"type": "pq", "P": 32}, {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, {"type": "hnsw", "M": 16}],
}

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name, spec in SPECS.items():
        with open(os.path.join(here, name), "w") as f:
            json.dump(spec, f)
    print("wrote", len(SPECS), "specification files")
