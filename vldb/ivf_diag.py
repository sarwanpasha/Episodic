#!/usr/bin/env python3
"""Where an inverted-file index loses the labelled events.

One pass over the stream gives, for every query, the exact rank of its best
labelled event, the coarse list each event falls in, and four filled indexes:
IVF-PQ as benchmarked, IVF-PQ without residual coding, IVF with uncompressed
vectors (coarse loss only), and IVF-PQ trained with the front events
over-represented.  Recall is then read at a range of nprobe values.
"""
import argparse, json, time
import numpy as np
import faiss


def log(*a):
    print("[diag]", *a, flush=True)


def wilson(h, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - w), float(c + w)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--k2", type=int, default=500)
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--step", type=int, default=250000)
    ap.add_argument("--front-share", type=float, default=0.25)
    ap.add_argument("--train-range", default="")
    ap.add_argument("--only-front", action="store_true")
    a = ap.parse_args()
    faiss.omp_set_num_threads(a.threads)
    m = json.load(open(a.meta))
    N, D = m["N"], m["D"]
    V = np.memmap(m["vectors"], dtype=np.float16, mode="r", shape=(N, D))
    ev = np.load(m["ev_sess"])
    Q = np.ascontiguousarray(np.load(m["query_vectors"]).astype(np.float32)[:a.nq])
    gold = np.load(m["q_gold_sess"], allow_pickle=True)[:a.nq]
    nq, k, nlist = len(Q), a.k, a.nlist
    nf = int(m.get("n_front", m.get("n_locomo", m.get("n_lme", 0))))
    log("N", N, "nq", nq, "front events", nf)

    # labelled events of each query, and the best of them under exact scoring
    order = np.argsort(ev, kind="stable")
    evs = ev[order]
    gold_ev, best, thr = [], np.zeros(nq, np.int64), np.full(nq, np.inf, np.float32)
    for i in range(nq):
        ids = [order[np.searchsorted(evs, s, "left"):np.searchsorted(evs, s, "right")]
               for s in np.asarray(gold[i]).ravel().tolist()]
        g = np.sort(np.concatenate(ids)) if ids else np.zeros(0, np.int64)
        gold_ev.append(g)
        if len(g):
            s = V[g].astype(np.float32) @ Q[i]
            best[i], thr[i] = g[int(np.argmax(s))], float(s.max())
    vidx = np.array([i for i in range(nq) if len(gold_ev[i])])
    log("queries with labels", len(vidx), "mean labelled events", float(np.mean([len(gold_ev[i]) for i in vidx])))

    # training samples: the benchmark's, and one with the front events over-represented
    rng = np.random.default_rng(0)
    ns = min(N, max(50 * nlist, 100000))
    xt = V[np.sort(rng.choice(N, ns, replace=False))].astype(np.float32)
    variants = []

    def add_variant(name, kind, train, residual=True):
        q = faiss.IndexFlatIP(D)
        if kind == "flat":
            ix = faiss.IndexIVFFlat(q, D, nlist, faiss.METRIC_INNER_PRODUCT)
        else:
            ix = faiss.IndexIVFPQ(q, D, nlist, a.P, 8, faiss.METRIC_INNER_PRODUCT)
            ix.by_residual = residual
        t = time.time()
        ix.train(train)
        log("trained", name, "in %.0f s" % (time.time() - t))
        variants.append({"name": name, "q": q, "ix": ix, "assign": np.zeros(N, np.int32)})

    if not a.only_front:
        add_variant("ivfpq", "pq", xt)
        add_variant("ivfpq_noresidual", "pq", xt, residual=False)
        add_variant("ivfflat", "flat", xt)
    if nf:
        take = int(a.front_share * ns)
        lo, hi = [int(v) for v in a.train_range.split(":")] if a.train_range else (0, nf)
        fi = np.sort(lo + rng.choice(hi - lo, take, replace=(hi - lo) < take))
        xf = np.concatenate([xt[:ns - take], V[fi].astype(np.float32)])
        add_variant("ivfpq_front_trained", "pq", xf)
        del xf
    del xt

    rank = np.zeros(nq, np.int64)
    t0 = time.time()
    for s in range(0, N, a.step):
        x = np.ascontiguousarray(V[s:s + a.step], dtype=np.float32)
        S = Q @ x.T
        rank += (S > (thr + 1e-6)[:, None]).sum(1)
        del S
        for v in variants:
            v["assign"][s:s + len(x)] = v["q"].search(x, 1)[1][:, 0]
            v["ix"].add(x)
        if (s // a.step) % 6 == 0:
            log("pass", s + len(x), "/", N, "%.0f s" % (time.time() - t0))
    gr = rank[vidx]
    res = {"meta": a.meta, "N": int(N), "nq": int(nq), "labelled": int(len(vidx)), "k": k,
           "nlist": nlist, "P": a.P, "train_n": int(ns), "front": nf, "front_share": a.front_share, "train_range": a.train_range,
           "exact": {"recall_at": {str(c): float((gr < c).mean()) for c in (1, 10, 100, 500, 1000, 5000, 50000)},
                     "ci_at_k": wilson(int((gr < k).sum()), len(gr)),
                     "rank_quantiles": {str(c): float(np.quantile(gr, c)) for c in (0.1, 0.25, 0.5, 0.75, 0.9)}},
           "variants": {}}
    log("exact recall@%d %.4f  median rank %.0f" % (k, float((gr < k).mean()), float(np.median(gr))))
    ex_hit = gr < k
    probes = [p for p in (1, 4, 16, 64, 256, 1024, 4096) if p <= nlist]
    Vb = np.stack([np.asarray(V[int(b)], dtype=np.float32) for b in best[vidx]])

    for v in variants:
        name, ix, asg = v["name"], v["ix"], v["assign"]
        Dc, L = v["q"].search(Q, nlist)
        pos = np.empty_like(L)
        pos[np.arange(nq)[:, None], L] = np.arange(nlist)[None, :]
        sizes = np.bincount(asg, minlength=nlist)
        bl = asg[best[vidx]]
        r_best = pos[vidx, bl]
        r_any = np.array([pos[i, asg[gold_ev[i]]].min() for i in vidx])
        cent = v["q"].reconstruct_n(0, nlist)
        o = {"best_list_rank_quantiles": {str(c): float(np.quantile(r_best, c)) for c in (0.1, 0.25, 0.5, 0.75, 0.9)},
             "list_bound_any": {str(p): float((r_any < p).mean()) for p in probes},
             "list_bound_best": {str(p): float((r_best < p).mean()) for p in probes},
             "list_bound_best_given_exact_hit": {str(p): float((r_best[ex_hit] < p).mean()) if ex_hit.any() else 0.0 for p in probes},
             "q_to_nearest_centroid": float(Dc[vidx, 0].mean()),
             "q_to_best_event_centroid": float(Dc[vidx, r_best].mean()),
             "best_event_to_own_centroid": float(np.sum(Vb * cent[bl], 1).mean()),
             "q_to_best_event": float(thr[vidx].mean()),
             "mean_list_size": float(N / nlist), "best_event_list_size": float(sizes[bl].mean()),
             "largest_list": int(sizes.max()), "empty_lists": int((sizes == 0).sum()), "recall": {}}
        if nf:
            fc = np.bincount(asg[:nf], minlength=nlist)
            o["front_lists_used"] = int((fc > 0).sum())
            o["front_share_in_top16_lists"] = float(np.sort(fc)[-16:].sum() / nf)
            o["front_fraction_of_best_event_list"] = float((fc[bl] / np.maximum(sizes[bl], 1)).mean())
        for p in probes:
            ix.nprobe = p
            t = time.time()
            _, I = ix.search(Q, a.k2)
            dt = time.time() - t
            h = int(sum(bool(np.isin(I[i, :k], gold_ev[i]).any()) for i in vidx))
            h2 = int(sum(bool(np.isin(I[i], gold_ev[i]).any()) for i in vidx))
            o["recall"][str(p)] = {"recall": h / len(vidx), "ci": wilson(h, len(vidx)), "recall_at_k2": h2 / len(vidx), "ci_k2": wilson(h2, len(vidx)), "batch_ms_per_query": 1000 * dt / nq}
            log("%s np%-4d rec %.4f bound %.4f" % (name[:14], p, h / len(vidx), o["list_bound_any"][str(p)]))
        res["variants"][name] = o
        json.dump(res, open(a.out, "w"), indent=1)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
