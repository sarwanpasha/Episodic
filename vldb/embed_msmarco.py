#!/usr/bin/env python3
"""Embed the MS MARCO passage collection with the paper's primary encoder.

Writes fp16 shards to stream/msmarco/part_%04d.npy so the job is restartable:
a shard already on disk is skipped.  A final pass concatenates the shards into
one memmap, stream/msmarco_vectors.f16, plus a sidecar json.
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = "."
TSV = os.path.join(ROOT, "data/msmarco/collection.tsv")
OUTD = os.path.join(ROOT, "stream/msmarco")
MODEL = os.path.join(ROOT, "models/all-mpnet-base-v2")


def log(*a):
    print("[msmarco]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=0)
    ap.add_argument("--concat-only", action="store_true", dest="concat_only")
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)

    log("reading", TSV)
    texts = []
    with open(TSV, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.rstrip("\n").split("\t", 1)
            texts.append(t[1] if len(t) > 1 else "")
            if a.limit and len(texts) >= a.limit:
                break
    N = len(texts)
    log("passages", N)

    from sentence_transformers import SentenceTransformer
    import torch
    m = SentenceTransformer(MODEL, model_kwargs={"torch_dtype": torch.bfloat16})
    m.max_seq_length = a.maxlen
    D = m.get_sentence_embedding_dimension()
    log("model dim", D, "maxlen", a.maxlen)

    dev = [f"cuda:{i}" for i in range(min(a.gpus, torch.cuda.device_count()))]
    log("devices", dev)
    pool = m.start_multi_process_pool(target_devices=dev)

    nchunks = (N + a.chunk - 1) // a.chunk
    t0 = time.time()
    hi = a.hi if a.hi > 0 else nchunks
    todo = [] if a.concat_only else range(a.lo, min(hi, nchunks))
    for c in todo:
        path = os.path.join(OUTD, "part_%04d.npy" % c)
        if os.path.exists(path):
            log("skip chunk", c, "(exists)")
            continue
        lo, hi = c * a.chunk, min((c + 1) * a.chunk, N)
        tc = time.time()
        V = m.encode_multi_process(texts[lo:hi], pool, batch_size=a.batch,
                                   normalize_embeddings=True)
        np.save(path, V.astype(np.float16))
        done = hi
        el = time.time() - t0
        log("chunk %d/%d  [%d,%d)  %.0fs  cum %.0fs  rate %.0f/s  eta %.0fs"
            % (c + 1, nchunks, lo, hi, time.time() - tc, el, done / max(el, 1e-9),
               (N - done) / max(done / max(el, 1e-9), 1e-9)))
    m.stop_multi_process_pool(pool)
    missing = [c for c in range(nchunks) if not os.path.exists(os.path.join(OUTD, "part_%04d.npy" % c))]
    if missing:
        log("shards still missing:", missing); print("SHARD_DONE", flush=True); return

    # concatenate into one fp16 memmap
    out = os.path.join(ROOT, "stream/msmarco_vectors.f16")
    log("concatenating ->", out)
    mm = np.memmap(out, dtype=np.float16, mode="w+", shape=(N, D))
    off = 0
    for c in range(nchunks):
        V = np.load(os.path.join(OUTD, "part_%04d.npy" % c))
        mm[off:off + V.shape[0]] = V
        off += V.shape[0]
    mm.flush(); del mm
    assert off == N, (off, N)
    json.dump({"N": N, "D": D, "dtype": "float16", "path": out,
               "model": "all-mpnet-base-v2", "maxlen": a.maxlen,
               "source": "MS MARCO passage collection"},
              open(os.path.join(ROOT, "stream/msmarco_meta.json"), "w"), indent=1)
    log("done", N, D)
    print("MSMARCO_EMBED_DONE", flush=True)


if __name__ == "__main__":
    main()
