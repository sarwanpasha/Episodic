#!/usr/bin/env python3
"""Fourth round of experiments.

designs: label recall, overlap with the exact top-k, and a paired test against
         exact search for a set of index designs, with latency sweeps.
train:   inverted files and product quantizers trained on a stream prefix and
         then frozen, and on samples with a varying share of the target turns.
tenant:  per-tenant stores (own turns plus documents) served by per-tenant
         indexes or by one shared index with a tenant filter.
"""
import argparse, json, math, os, sys, time
import numpy as np
import faiss

ROOT = os.environ.get("EPISODIC_ROOT", ".")  # repository root; holds vldb/ and data/
K = 10
NS = 204800
IP = faiss.METRIC_INNER_PRODUCT


def log(*a):
    print("[exp4]", *a, flush=True)


def wilson(h, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - w, c + w]


def mcnemar(ref, alt):
    """Exact two-sided McNemar test on paired per-question hits."""
    n01 = int((ref & ~alt).sum())
    n10 = int((~ref & alt).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1))
    return n01, n10, float(min(1.0, 2 * tail / 2 ** n))


class Stream:
    def __init__(self, meta_path, limit=0):
        self.m = json.load(open(meta_path))
        self.N, self.D = self.m["N"], self.m["D"]
        self.V = np.memmap(self.m["vectors"], dtype=np.float16, mode="r", shape=(self.N, self.D))
        if limit:
            self.N = min(self.N, limit)

    def chunks(self, step=250000):
        for a in range(0, self.N, step):
            yield a, np.ascontiguousarray(self.V[a:min(a + step, self.N)], dtype=np.float32)

    def take(self, ids):
        return np.ascontiguousarray(self.V[np.asarray(ids)], dtype=np.float32)


def load_queries(meta_path, nq, offset=0):
    m = json.load(open(meta_path))
    ev = np.load(m["ev_sess"])
    Q = np.ascontiguousarray(np.load(m["query_vectors"]).astype(np.float32)[:nq])
    gold = np.load(m["q_gold_sess"], allow_pickle=True)[:nq]
    order = np.argsort(ev, kind="stable")
    evs = ev[order]
    G = []
    for g in gold:
        ids = [order[np.searchsorted(evs, x, "left"):np.searchsorted(evs, x, "right")]
               for x in np.asarray(g).ravel().tolist()]
        G.append((np.sort(np.concatenate(ids)) + offset).astype(np.int64) if ids else np.zeros(0, np.int64))
    return Q, G


def hits(I, G):
    return np.array([bool(np.isin(I[i], G[i]).any()) for i in range(len(G))])


def exact_topk(st, Q, k=K):
    nq = len(Q)
    bs = np.full((nq, k), -np.inf, np.float32)
    bi = np.full((nq, k), -1, np.int64)
    for a, x in st.chunks():
        S = Q @ x.T
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        cs = np.concatenate([bs, np.take_along_axis(S, idx, 1)], 1)
        ci = np.concatenate([bi, idx + a], 1)
        o = np.argsort(-cs, 1)[:, :k]
        bs, bi = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)
    return bi


def add_all(st, indexes):
    t = time.time()
    for a, x in st.chunks():
        for ix in indexes:
            ix.add(x)
    log("added", st.N, "events to", len(indexes), "indexes in %.0f s" % (time.time() - t))


def nbytes(ix):
    try:
        return int(faiss.serialize_index(ix).size)
    except Exception as e:
        log("serialize failed", repr(e)[:80])
        return None


def set_hnsw(ix, ef=None, efc=None):
    h = ix.index if isinstance(ix, faiss.IndexPreTransform) else ix
    h = faiss.downcast_index(h)
    if efc:
        h.hnsw.efConstruction = efc
    if ef:
        h.hnsw.efSearch = ef


def locomo_groups():
    sys.path.insert(0, os.path.join(ROOT, "vldb"))
    from build_locomo9m import build
    data = json.load(open(os.path.join(ROOT, "data/locomo10.json")))
    nt, nq = [], []
    for d in data:
        t, g, q = build([d])
        nt.append(len(t))
        nq.append(len(q))
    return np.cumsum([0] + nt), np.cumsum([0] + nq)


# ------------------------------------------------------------------ designs
def mode_designs(a):
    st = Stream(a.meta, a.limit)
    Q, G = load_queries(a.meta, a.nq)
    nq = len(Q)
    faiss.omp_set_num_threads(a.threads)
    rng = np.random.default_rng(0)
    xt = st.take(np.sort(rng.choice(st.N, min(NS, st.N), replace=False)))
    t = time.time()
    ex = exact_topk(st, Q)
    exh = hits(ex, G)
    log("exact done in %.0f s, recall %.4f" % (time.time() - t, exh.mean()))
    res = {"meta": a.meta, "N": st.N, "nq": nq, "rows": []}

    def row(name, I, extra):
        h = hits(I, G)
        ov = float(np.mean([len(np.intersect1d(I[i], ex[i])) / K for i in range(nq)]))
        n01, n10, p = mcnemar(exh, h)
        r = dict(name=name, recall=float(h.mean()), ci=wilson(int(h.sum()), nq), ann_recall=ov,
                 exact_only=n01, design_only=n10, mcnemar_p=p, hits="".join("1" if v else "0" for v in h))
        r.update(extra)
        res["rows"].append(r)
        json.dump(res, open(a.out, "w"))
        log("%-18s rec %.4f ann %.4f p %.3g %s" % (name, r["recall"], ov, p,
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in extra.items()}))

    row("exact", ex, {"bytes_per_event": 4.0 * st.D})
    specs = [("pq32", "PQ32", IP, None), ("pq64", "PQ64", IP, None), ("opq64", "OPQ64,PQ64", IP, None),
             ("sq8", "SQ8", IP, None), ("rabitq", "RaBitQ", faiss.METRIC_L2, None),
             ("ivf_rabitq", "IVF%d,RaBitQ" % a.nlist, faiss.METRIC_L2, [16, 64, 256]),
             ("ivfpq", "IVF%d,PQ64" % a.nlist, IP, [1, 4, 16, 64, 256]),
             ("hnsw", "HNSW16,Flat", IP, [16, 32, 64, 128, 256, 512]),
             ("hnsw_sq8", "HNSW16,SQ8", IP, [64, 256]), ("hnsw_pq64", "HNSW16,PQ64", IP, [64, 256])]
    for name, fac, met, sweep in specs:
        if a.only and name not in a.only.split(","):
            continue
        try:
            t = time.time()
            ix = faiss.index_factory(st.D, fac, met)
            if "HNSW" in fac:
                set_hnsw(ix, efc=80)
            ix.train(xt)
            add_all(st, [ix])
            build_s = time.time() - t
            nb = nbytes(ix)
            if "RaBitQ" in fac:
                try:
                    faiss.downcast_index(ix).qb = 8
                except Exception as e:
                    log("qb not set", repr(e)[:80])
            for par in (sweep or [None]):
                tag = name if par is None else "%s_%d" % (name, par)
                if par is not None and "IVF" in fac:
                    faiss.extract_index_ivf(ix).nprobe = par
                if par is not None and "HNSW" in fac:
                    set_hnsw(ix, ef=par)
                faiss.omp_set_num_threads(a.threads)
                _, I = ix.search(Q, K)
                faiss.omp_set_num_threads(1)
                lat = []
                for i in range(min(nq, a.nlat)):
                    t0 = time.perf_counter()
                    ix.search(Q[i:i + 1], K)
                    lat.append(time.perf_counter() - t0)
                faiss.omp_set_num_threads(a.threads)
                row(tag, I, {"bytes_per_event": (nb / st.N if nb else None), "p50_ms": 1e3 * float(np.median(lat)),
                             "mean_ms": 1e3 * float(np.mean(lat)), "build_s": build_s})
            del ix
        except Exception as e:
            log("FAILED", name, repr(e)[:300])
            res.setdefault("failed", {})[name] = repr(e)[:300]
            json.dump(res, open(a.out, "w"))


# -------------------------------------------------------------------- train
def mode_train(a):
    st = Stream(a.meta, a.limit)
    nf = int(st.m.get("n_front", st.m.get("n_locomo")))
    nlme = a.nlme
    sets = {"locomo": load_queries(a.meta, a.nq)}
    if a.lme_meta:
        sets["lme"] = load_queries(a.lme_meta, a.nq, nf)
    if a.ms_meta:
        sets["ms"] = load_queries(a.ms_meta, a.nq, nf)
    faiss.omp_set_num_threads(a.threads)
    rng = np.random.default_rng(0)
    ns = min(NS, st.N)
    base = rng.choice(st.N, ns, replace=False)
    try:
        tb, qb = locomo_groups()
        assert tb[-1] == nf and qb[-1] == len(sets["locomo"][0]), (tb[-1], qb[-1])
    except Exception as e:
        log("no conversation groups:", repr(e)[:200])
        tb = qb = None
    plan = []
    if a.set == "prefix":
        for n0 in [nf + nlme, 1000000, 3000000, st.N]:
            n0 = min(n0, st.N)
            idx = rng.choice(n0, min(n0, ns), replace=False)
            plan.append(("ivfpq_prefix_%d" % n0, "IVF%d,PQ64" % a.nlist, idx))
            plan.append(("pq64_prefix_%d" % n0, "PQ64", idx))
    else:
        for sh in [0.01, 0.05, 0.10, 0.25, 0.50]:
            take = int(sh * ns)
            idx = np.concatenate([rng.permutation(base)[:ns - take], rng.choice(nf, take, replace=nf < take)])
            plan.append(("ivfpq_share_%.2f" % sh, "IVF%d,PQ64" % a.nlist, idx))
        if tb is not None:
            take = int(0.25 * ns)
            idx = np.concatenate([rng.permutation(base)[:ns - take], rng.choice(int(tb[5]), take, replace=True)])
            plan.append(("ivfpq_half_0.25", "IVF%d,PQ64" % a.nlist, idx))
    built = []
    for name, fac, idx in plan:
        t = time.time()
        ix = faiss.index_factory(st.D, fac, IP)
        ix.train(st.take(np.sort(idx)))
        built.append((name, fac, ix))
        log("trained", name, "on", len(idx), "vectors in %.0f s" % (time.time() - t))
    add_all(st, [b[2] for b in built])
    Ql, Gl = sets["locomo"]
    best = np.array([g[int(np.argmax(st.take(g) @ Ql[i]))] if len(g) else 0 for i, g in enumerate(Gl)])
    res = {"meta": a.meta, "N": st.N, "set": a.set, "rows": []}
    for name, fac, ix in built:
        ivf = "IVF" in fac
        for p in ([16, 64] if ivf else [None]):
            r = {"name": name, "nprobe": p}
            if ivf:
                ix.nprobe = p
            for sname, (Q, G) in sets.items():
                _, I = ix.search(Q, K)
                h = hits(I, G)
                r[sname] = float(h.mean())
                r[sname + "_ci"] = wilson(int(h.sum()), len(h))
                if sname == "locomo" and qb is not None:
                    r["locomo_conv0_4"] = float(h[:qb[5]].mean())
                    r["locomo_conv5_9"] = float(h[qb[5]:].mean())
            if ivf and p == 16:
                quant = faiss.downcast_index(ix.quantizer)
                _, L = quant.search(Ql, ix.nlist)
                pos = np.empty_like(L)
                pos[np.arange(len(Ql))[:, None], L] = np.arange(ix.nlist)[None, :]
                bl = quant.search(st.take(np.sort(best)), 1)[1][:, 0]
                bl = bl[np.argsort(np.argsort(best))]
                r["locomo_median_list_rank"] = float(np.median(pos[np.arange(len(Ql)), bl]))
                fl = quant.search(st.take(np.arange(nf)), 1)[1][:, 0]
                fc = np.bincount(fl, minlength=ix.nlist)
                r["locomo_lists_used"] = int((fc > 0).sum())
                r["locomo_share_top16_lists"] = float(np.sort(fc)[-16:].sum() / nf)
            res["rows"].append(r)
            json.dump(res, open(a.out, "w"))
            log(name, p, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})


# ------------------------------------------------------------------- tenant
def mode_tenant(a):
    st = Stream(a.meta, a.limit)
    nf = int(st.m.get("n_front", st.m.get("n_locomo")))
    Q, G = load_queries(a.meta, 10 ** 9)
    tb, qb = locomo_groups()
    assert tb[-1] == nf and qb[-1] == len(Q), (tb[-1], qb[-1])
    doc0 = nf + a.nlme
    ndoc = st.N - doc0
    faiss.omp_set_num_threads(a.threads)
    rng = np.random.default_rng(0)
    xt = st.take(np.sort(rng.choice(st.N, min(NS, st.N), replace=False)))
    shared = {}
    for name, fac in [("pq64", "PQ64"), ("ivfpq", "IVF%d,PQ64" % a.nlist), ("hnsw", "HNSW16,Flat")]:
        if a.only and name not in a.only.split(","):
            continue
        ix = faiss.index_factory(st.D, fac, IP)
        if "HNSW" in fac:
            set_hnsw(ix, efc=80)
        ix.train(xt)
        shared[name] = ix
    add_all(st, list(shared.values()))
    sizes = {k: (nbytes(v) if k != "hnsw" else None) for k, v in shared.items()}
    res = {"meta": a.meta, "N": st.N, "rows": [], "errors": {}}
    for c in [0.1, 0.3]:
        perm = rng.permutation(ndoc)
        used = 0
        acc = {}

        def rec(name, I, lat, nb, n_ev, qs):
            d = acc.setdefault(name, {"h": [], "lat": [], "bytes": 0, "events": 0})
            d["h"].append(hits(I, [G[i] for i in qs]))
            d["lat"].append(lat)
            d["bytes"] += nb or 0
            d["events"] += n_ev

        for t in range(len(tb) - 1):
            turns = np.arange(tb[t], tb[t + 1])
            nd = min(int(round(len(turns) * (1 - c) / c)), ndoc - used)
            ids = np.concatenate([turns, doc0 + np.sort(perm[used:used + nd])]).astype(np.int64)
            used += nd
            X = st.take(ids)
            qs = np.arange(qb[t], qb[t + 1])
            Qt = np.ascontiguousarray(Q[qs])
            faiss.omp_set_num_threads(1)
            t0 = time.perf_counter()
            I = ids[np.argsort(-(Qt @ X.T), 1)[:, :K]]
            rec("pt_exact", I, (time.perf_counter() - t0) / len(qs), X.nbytes, len(ids), qs)

            def per_tenant(name, make):
                try:
                    ix = make()
                    t0 = time.perf_counter()
                    _, J = ix.search(Qt, K)
                    lat = (time.perf_counter() - t0) / len(qs)
                    rec(name, np.where(J >= 0, ids[np.clip(J, 0, len(ids) - 1)], -1), lat, nbytes(ix), len(ids), qs)
                except Exception as e:
                    res["errors"][name] = repr(e)[:200]

            def mk(fac, nprobe=None, efc=None):
                def f():
                    ix = faiss.index_factory(st.D, fac, IP)
                    if efc:
                        set_hnsw(ix, efc=efc, ef=64)
                    ix.train(X)
                    ix.add(X)
                    if nprobe:
                        ix.nprobe = nprobe
                    return ix
                return f

            def shared_cb():
                ix = faiss.IndexPQ(st.D, 64, 8, IP)
                ix.pq = shared["pq64"].pq
                ix.is_trained = True
                ix.add(X)
                return ix

            per_tenant("pt_pq64_own_codebook", mk("PQ64"))
            if "pq64" in shared:
                per_tenant("pt_pq64_shared_codebook", shared_cb)
            per_tenant("pt_ivf64_pq64", mk("IVF64,PQ64", nprobe=8))
            per_tenant("pt_hnsw", mk("HNSW16,Flat", efc=80))
            per_tenant("pt_sq8", mk("SQ8"))
            try:
                sel = faiss.IDSelectorBatch(ids)
            except Exception:
                sel = faiss.IDSelectorBatch(len(ids), faiss.swig_ptr(ids))

            def filtered(name, key, params, sub=None):
                if key not in shared:
                    return
                try:
                    qq = qs if sub is None else qs[:sub]
                    Qs = np.ascontiguousarray(Q[qq])
                    t0 = time.perf_counter()
                    _, J = shared[key].search(Qs, K, params=params)
                    rec(name, J, (time.perf_counter() - t0) / len(qq), None, len(ids), qq)
                except Exception as e:
                    res["errors"][name] = repr(e)[:200]

            for p in [16, 256, a.nlist]:
                filtered("shared_ivfpq_filter_np%d" % p, "ivfpq", faiss.SearchParametersIVF(sel=sel, nprobe=p), sub=(40 if p > 256 else None))
            filtered("shared_hnsw_filter_ef64", "hnsw", faiss.SearchParametersHNSW(sel=sel, efSearch=64), sub=5)
            try:
                filtered("shared_pq64_filter", "pq64", faiss.SearchParametersPQ(sel=sel), sub=20)
            except Exception as e:
                res["errors"]["shared_pq64_filter"] = repr(e)[:200]
            log("share", c, "tenant", t, "events", len(ids), "questions", len(qs))
        for name, d in acc.items():
            h = np.concatenate(d["h"])
            key = "ivfpq" if "ivfpq" in name else ("pq64" if "pq64" in name else "hnsw")
            if name.startswith("shared"):
                bpe = sizes.get(key) / st.N if sizes.get(key) else None
            else:
                bpe = d["bytes"] / d["events"] if d["bytes"] else None
            r = dict(share=c, name=name, recall=float(h.mean()), ci=wilson(int(h.sum()), len(h)), n=int(len(h)),
                     ms_per_query=1e3 * float(np.mean(d["lat"])), bytes_per_event=bpe,
                     events_per_tenant=d["events"] / (len(tb) - 1))
            res["rows"].append(r)
            log(c, "%-28s rec %.4f n %d ms %.3f B/ev %s" % (name, r["recall"], r["n"], r["ms_per_query"], bpe))
        json.dump(res, open(a.out, "w"))
    log("errors", res["errors"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["designs", "train", "tenant"])
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--nlat", type=int, default=200)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--nlme", type=int, default=246750)
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--set", default="prefix", choices=["prefix", "share"])
    ap.add_argument("--lme-meta", default="", dest="lme_meta")
    ap.add_argument("--ms-meta", default="", dest="ms_meta")
    a = ap.parse_args()
    {"designs": mode_designs, "train": mode_train, "tenant": mode_tenant}[a.mode](a)
    print("EXP4_DONE", flush=True)
