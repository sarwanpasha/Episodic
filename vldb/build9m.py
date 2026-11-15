#!/usr/bin/env python3
"""Assemble the 9M stream: LongMemEval events first, MS MARCO passages after.

Keeping the LongMemEval events at indices [0, 246750) means every gold label,
session id and query vector carries over unchanged, so recall@10 stays
measurable at 9M and the dilution curve extends by a factor of 37.  Written by
streaming the shards straight to disk: nothing holds 14 GB in RAM, and no
intermediate concatenation of MS MARCO is materialized, which matters because
the project is near its storage quota.
"""
import json, os
import numpy as np

ROOT = "."
LME = os.path.join(ROOT, "stream/lme_turn.npz")
SHARDS = os.path.join(ROOT, "stream/msmarco")
OUT = os.path.join(ROOT, "stream/s9m")


def log(*a):
    print("[build9m]", *a, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = sorted(f for f in os.listdir(SHARDS)
                   if f.startswith("part_") and f.endswith(".npy"))
    log("shards", len(parts))

    z = np.load(LME, allow_pickle=True)
    Ve = z["vectors"]
    Ne, De = Ve.shape
    log("lme", Ne, De)

    out = os.path.join(OUT, "vectors.f16")
    tmp = out + ".tmp"
    N = 0
    with open(tmp, "wb", buffering=4 * 1024 * 1024) as fo:
        fo.write(np.ascontiguousarray(Ve, dtype=np.float16).tobytes())
        N += Ne
        for p in parts:
            a = np.load(os.path.join(SHARDS, p), mmap_mode="r")
            assert int(a.shape[1]) == De, (p, a.shape)
            step = 100000
            for lo in range(0, a.shape[0], step):
                fo.write(np.ascontiguousarray(a[lo:lo + step],
                                              dtype=np.float16).tobytes())
            N += int(a.shape[0])
            log("copied", p, int(a.shape[0]), "cum", N)
            del a
    os.replace(tmp, out)
    sz = os.path.getsize(out)
    assert sz == N * De * 2, (sz, N, De)
    log("wrote", out, N, De, sz / 1e9, "GB")

    # labels: LongMemEval sessions keep their ids, MS MARCO gets -1
    ev = np.full(N, -1, dtype=np.int32)
    ev[:Ne] = z["ev_sess"].astype(np.int32)
    np.save(os.path.join(OUT, "ev_sess.npy"), ev)
    np.save(os.path.join(OUT, "query_vectors.npy"),
            z["query_vectors"].astype(np.float16))
    np.save(os.path.join(OUT, "q_gold_sess.npy"),
            np.array(z["q_gold_sess"], dtype=object), allow_pickle=True)

    json.dump({"N": int(N), "D": int(De), "n_lme": int(Ne),
               "n_msmarco": int(N - Ne), "dtype": "float16", "vectors": out,
               "ev_sess": os.path.join(OUT, "ev_sess.npy"),
               "query_vectors": os.path.join(OUT, "query_vectors.npy"),
               "q_gold_sess": os.path.join(OUT, "q_gold_sess.npy"),
               "note": "LongMemEval events occupy [0, n_lme); MS MARCO distractors follow"},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    log("done N =", N)
    print("BUILD9M_DONE", flush=True)


if __name__ == "__main__":
    main()
