#!/usr/bin/env python3
"""The 9M stream under a second encoder (bge-base-en-v1.5).

Same layout as the first: LongMemEval events at the front so gold labels and
query vectors carry over, MS MARCO passages after as distractors.
"""
import json, os
import numpy as np

ROOT = "."
LME = os.path.join(ROOT, "stream/lme_turn_bge.npz")
MS = os.path.join(ROOT, "stream/msmarco_bge_vectors.f16")
OUT = os.path.join(ROOT, "stream/s9m_bge")


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(LME, allow_pickle=True)
    Ve = z["vectors"]
    Ne, D = Ve.shape
    Nm = os.path.getsize(MS) // (D * 2)
    assert Nm == 8841823, Nm
    out = os.path.join(OUT, "vectors.f16")
    with open(out + ".tmp", "wb", buffering=8 << 20) as fo, open(MS, "rb") as fi:
        fo.write(np.ascontiguousarray(Ve, dtype=np.float16).tobytes())
        while True:
            buf = fi.read(256 << 20)
            if not buf:
                break
            fo.write(buf)
    os.replace(out + ".tmp", out)
    N = Ne + Nm
    assert os.path.getsize(out) == N * D * 2
    ev = np.full(N, -1, dtype=np.int32)
    ev[:Ne] = z["ev_sess"].astype(np.int32)
    np.save(os.path.join(OUT, "ev_sess.npy"), ev)
    np.save(os.path.join(OUT, "query_vectors.npy"), z["query_vectors"].astype(np.float16))
    np.save(os.path.join(OUT, "q_gold_sess.npy"), np.array(z["q_gold_sess"], dtype=object), allow_pickle=True)
    json.dump({"N": int(N), "D": int(D), "n_lme": int(Ne), "n_msmarco": int(Nm), "dtype": "float16",
               "encoder": "bge-base-en-v1.5", "vectors": out,
               "ev_sess": os.path.join(OUT, "ev_sess.npy"),
               "query_vectors": os.path.join(OUT, "query_vectors.npy"),
               "q_gold_sess": os.path.join(OUT, "q_gold_sess.npy")},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print("[bge9m] done N =", N, flush=True)
    print("BGE9M_DONE", flush=True)


if __name__ == "__main__":
    main()
