#!/usr/bin/env python3
"""Minimal working example. Needs only numpy and faiss; runs in about a minute.

It builds a small synthetic stream in the on-disk format that every script in
vldb/ reads, then compares four index designs on it:

  * recall@10 against planted answers (hit rate: one labeled event in the top 10),
  * overlap with the exact top 10,
  * resident bytes per event, measured from the serialized index and predicted
    from the closed form S(N) = S0 + b*N,
  * median single-thread latency.

Usage (from the repository root):

    python examples/minimal_example.py
    python vldb/exp4.py --mode designs --meta example_stream/meta.json \
        --out example_stream/designs.json --nq 200 --nlist 64 --threads 4

The second command runs the full design benchmark of the study on the same
synthetic stream.
"""
import argparse, json, os, time
import numpy as np
import faiss

K = 10


def make_stream(out, n, d, n_topics, nq, seed=0):
    """Write a synthetic stream: clustered unit vectors plus queries with one labeled event each."""
    rng = np.random.default_rng(seed)
    topics = rng.standard_normal((n_topics, d)).astype(np.float32)
    V = topics[rng.integers(0, n_topics, n)] + 0.7 * rng.standard_normal((n, d)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    answers = rng.choice(n, nq, replace=False)
    Q = V[answers] + 0.35 * rng.standard_normal((nq, d)).astype(np.float32) / np.sqrt(d) * 4
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    os.makedirs(out, exist_ok=True)
    full = lambda f: os.path.abspath(os.path.join(out, f))
    V.astype(np.float16).tofile(full("vectors.f16"))            # N x D float16, row i = event i
    np.save(full("ev_sess.npy"), np.arange(n, dtype=np.int32))  # label id of every event
    np.save(full("query_vectors.npy"), Q.astype(np.float16))    # one row per question
    gold = np.empty(nq, dtype=object)
    for i, a in enumerate(answers):
        gold[i] = np.array([a], dtype=np.int32)                 # label ids that answer question i
    np.save(full("q_gold_sess.npy"), gold, allow_pickle=True)
    meta = {"N": n, "D": d, "dtype": "float16", "vectors": full("vectors.f16"), "ev_sess": full("ev_sess.npy"),
            "query_vectors": full("query_vectors.npy"), "q_gold_sess": full("q_gold_sess.npy"), "n_front": 0}
    json.dump(meta, open(full("meta.json"), "w"), indent=1)
    return full("meta.json")


def load_stream(meta_path):
    m = json.load(open(meta_path))
    V = np.fromfile(m["vectors"], dtype=np.float16).reshape(m["N"], m["D"]).astype(np.float32)
    Q = np.load(m["query_vectors"]).astype(np.float32)
    gold = [set(np.asarray(g).tolist()) for g in np.load(m["q_gold_sess"], allow_pickle=True)]
    return V, Q, np.load(m["ev_sess"]), gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="example_stream")
    ap.add_argument("--n", type=int, default=50000, help="events in the stream")
    ap.add_argument("--d", type=int, default=128, help="embedding dimension")
    ap.add_argument("--nq", type=int, default=200, help="questions")
    a = ap.parse_args()
    meta = make_stream(a.out, a.n, a.d, n_topics=200, nq=a.nq)
    V, Q, ev, gold = load_stream(meta)
    N, D = V.shape
    P, L, M = 32, 64, 16                       # PQ bytes, inverted lists, graph degree
    exact = faiss.IndexFlatIP(D)
    exact.add(V)
    _, top = exact.search(Q, K)
    # (name, factory string, fixed bytes S0, bytes per event b) from the closed forms of the study
    designs = [("Exact", "Flat", 0, 4 * D),
               ("PQ-%d" % P, "PQ%d" % P, 1024 * D, P),
               ("IVF-PQ", "IVF%d,PQ%d" % (L, P), 4 * L * D + 1024 * D, P + 8),
               ("HNSW", "HNSW%d,Flat" % M, 0, 4 * D + 8 * M)]
    print("stream: N=%d events, D=%d, %d questions -> %s" % (N, D, len(Q), meta))
    print("%-8s %9s %9s %12s %12s %9s" % ("design", "recall@10", "overlap", "B/ev meas.", "B/ev model", "p50 ms"))
    for name, fac, s0, b in designs:
        ix = faiss.index_factory(D, fac, faiss.METRIC_INNER_PRODUCT)
        ix.train(V)
        ix.add(V)
        if name == "IVF-PQ":
            faiss.extract_index_ivf(ix).nprobe = 8
        _, I = ix.search(Q, K)
        hit = np.mean([bool(gold[i] & set(ev[I[i][I[i] >= 0]].tolist())) for i in range(len(Q))])
        overlap = np.mean([len(set(I[i].tolist()) & set(top[i].tolist())) / K for i in range(len(Q))])
        measured = faiss.serialize_index(ix).size / N
        faiss.omp_set_num_threads(1)
        lat = []
        for i in range(len(Q)):
            t = time.perf_counter()
            ix.search(Q[i:i + 1], K)
            lat.append(time.perf_counter() - t)
        faiss.omp_set_num_threads(faiss.omp_get_max_threads())
        print("%-8s %9.3f %9.3f %12.1f %12.1f %9.3f" % (name, hit, overlap, measured, b + s0 / N, 1e3 * np.median(lat)))
    print("break-even length N* = S0/b: PQ-%d %d events, IVF-PQ %d events" % (P, 1024 * D // P, (4 * L * D + 1024 * D) // (P + 8)))


if __name__ == "__main__":
    main()
