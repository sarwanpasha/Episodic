#!/usr/bin/env python3
"""Two further baselines and the cost of change.

The factory mode benchmarks indexes named by a FAISS factory string (rotated
product quantization, scalar quantization) under the same accounting as the
rest.  The update mode measures what the rebuild profile cannot: the price of
appending events to a standing index one at a time or in batches, and of
deleting them, since an episodic stream grows while it is being queried.
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = "."
sys.path.insert(0, os.path.join(ROOT, "vldb"))
sys.path.insert(0, ROOT)
from sysbench import peak_rss_mb, log  # noqa: E402
from sysbench2 import load_stream, set_threads, recall_at_k, qps_threads  # noqa: E402


class Fac:
    def __init__(self, spec, D):
        import faiss
        self.f, self.spec, self.D = faiss, spec, D
        self.name, self.family = spec["name"], "faiss-" + spec["family"]

    def predicted(self, N, D):
        s = self.spec
        if s["family"] == "sq":      # codes, plus a minimum and a range per dimension
            return N * D * s["bits"] // 8 + 2 * 4 * D
        if s["family"] == "opq":     # codes, codebook, rotation matrix
            return N * s["P"] + 4 * 256 * D + 4 * D * D
        raise ValueError(s)

    def build(self, V):
        f = self.f
        ix = f.index_factory(self.D, self.spec["factory"], f.METRIC_INNER_PRODUCT)
        n = V.shape[0]
        ns = min(n, 500000)
        sel = np.sort(np.random.default_rng(0).choice(n, ns, replace=False))
        ix.train(V[sel])
        ix.add(V)
        self.ix = ix

    def save(self, path):
        self.f.write_index(self.ix, path + ".faiss")
        return os.path.getsize(path + ".faiss")

    def search(self, q, k):
        _, I = self.ix.search(q.reshape(1, -1).astype(np.float32), k)
        return I[0]


def mode_factory(a, V, Q, ev, gold, specs, D):
    N = V.shape[0]
    Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
    out = []
    for sp in specs:
        idx = Fac(sp, D)
        set_threads(a.build_threads)
        t = time.time(); idx.build(Vf); bs = time.time() - t
        set_threads(1)
        ser = idx.save(os.path.join(a.workdir, idx.name))
        for i in range(20):
            idx.search(Q[i], a.k)
        lat = []
        for _ in range(a.reps):
            for i in range(Q.shape[0]):
                t0 = time.perf_counter(); idx.search(Q[i], a.k)
                lat.append((time.perf_counter() - t0) * 1000)
        lat = np.array(lat)
        rec = recall_at_k(idx, Q, gold, ev, a.k)
        qt = qps_threads(idx, Q, a.k, a.threads, a.qps_seconds)
        pred = idx.predicted(N, D)
        out.append(dict(name=idx.name, family=idx.family, N=int(N), D=int(D), nq=int(Q.shape[0]),
                        predicted_B_per_event=pred / N, serialized_B_per_event=ser / N,
                        serialized_over_predicted=ser / float(pred),
                        peak_rss_MB=peak_rss_mb(), build_s=bs, recall_at_k=rec,
                        lat_ms_p50=float(np.percentile(lat, 50)),
                        lat_ms_p95=float(np.percentile(lat, 95)),
                        lat_ms_p99=float(np.percentile(lat, 99)),
                        qps_1thread=float(1000.0 / lat.mean()),
                        qps_nthread=float(qt), threads=a.threads))
        r = out[-1]
        log("  %-14s pred %8.1f ser %8.1f rec %.3f p50 %8.3f qps1 %8.1f"
            % (r["name"], r["predicted_B_per_event"], r["serialized_B_per_event"],
               r["recall_at_k"], r["lat_ms_p50"], r["qps_1thread"]))
        json.dump(out, open(a.out, "w"), indent=1)
        del idx
    return out


def mk(kind, D, N):
    import faiss
    IP = faiss.METRIC_INNER_PRODUCT
    if kind == "flat":
        return faiss.IndexFlatIP(D)
    if kind == "sq8":
        return faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, IP)
    if kind == "pq32":
        return faiss.IndexPQ(D, 32, 8, IP)
    if kind == "ivfpq":
        return faiss.IndexIVFPQ(faiss.IndexFlatIP(D), D, 4096, 64, 8, IP)
    if kind == "hnsw":
        ix = faiss.IndexHNSWFlat(D, 16, IP)
        ix.hnsw.efConstruction = 80
        return ix
    if kind == "hnswlib":
        import hnswlib
        ix = hnswlib.Index(space="ip", dim=D)
        ix.init_index(max_elements=N, ef_construction=80, M=16)
        return ix
    raise ValueError(kind)


def mode_update(a, V, specs, D):
    import faiss
    N = V.shape[0]
    hold = a.holdout
    N0 = N - hold
    Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
    base, new = Vf[:N0], Vf[N0:]
    rng = np.random.default_rng(0)
    out = []
    for sp in specs:
        kind = sp["kind"]
        ix = mk(kind, D, N)
        lib = kind == "hnswlib"
        set_threads(a.build_threads)
        t = time.time()
        if lib:
            ix.add_items(base, np.arange(N0), num_threads=a.build_threads)
        else:
            sel = np.sort(rng.choice(N0, min(N0, 500000), replace=False))
            ix.train(base[sel])
            ix.add(base)
        bs = time.time() - t
        set_threads(1)
        res = dict(kind=kind, N0=int(N0), build_s=bs, insert={})
        pos = 0
        for bsz, nb in ((1, 1000), (100, 100), (10000, 10)):
            ts = []
            for _ in range(nb):
                x = new[pos:pos + bsz]
                t0 = time.perf_counter()
                if lib:
                    ix.add_items(x, np.arange(N0 + pos, N0 + pos + bsz), num_threads=1)
                else:
                    ix.add(x)
                ts.append(time.perf_counter() - t0)
                pos += bsz
            ts = np.array(ts)
            res["insert"][str(bsz)] = dict(events_per_s=float(bsz * nb / ts.sum()),
                                            ms_per_batch_p50=float(np.percentile(ts, 50) * 1000),
                                            ms_per_batch_p99=float(np.percentile(ts, 99) * 1000))
        ids = np.sort(rng.choice(N0, a.ndelete, replace=False)).astype(np.int64)
        try:
            t0 = time.perf_counter()
            if lib:
                for i in ids:
                    ix.mark_deleted(int(i))
            else:
                ix.remove_ids(faiss.IDSelectorBatch(ids))
            el = time.perf_counter() - t0
            res["delete"] = dict(n=int(a.ndelete), seconds=el, events_per_s=float(a.ndelete / el),
                                 semantics="tombstone" if lib else "physical")
        except Exception as e:
            res["delete"] = dict(unsupported=repr(e)[:200])
        res["peak_rss_MB"] = peak_rss_mb()
        out.append(res)
        log("  %-8s build %7.1fs  ins1 %9.0f/s  ins100 %9.0f/s  ins10k %9.0f/s  del %s"
            % (kind, bs, res["insert"]["1"]["events_per_s"], res["insert"]["100"]["events_per_s"],
               res["insert"]["10000"]["events_per_s"], res["delete"]))
        json.dump(out, open(a.out, "w"), indent=1)
        del ix
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["factory", "update"])
    ap.add_argument("--stream", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nq", type=int, default=500)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--qps-seconds", type=int, default=10, dest="qps_seconds")
    ap.add_argument("--build-threads", type=int, default=1, dest="build_threads")
    ap.add_argument("--holdout", type=int, default=201000)
    ap.add_argument("--ndelete", type=int, default=10000)
    ap.add_argument("--workdir", default=os.path.join(ROOT, "vldb/idx9m"))
    a = ap.parse_args()
    V, Q, ev, gold = load_stream(a.stream, a.limit, a.nq)
    N, D = V.shape
    log("stream", a.stream, (N, D), "queries", Q.shape[0], "mode", a.mode)
    specs = json.load(open(a.specs))
    os.makedirs(a.workdir, exist_ok=True)
    if a.mode == "factory":
        res = mode_factory(a, V, Q, ev, gold, specs, D)
    else:
        res = mode_update(a, V, specs, D)
    json.dump(res, open(a.out, "w"), indent=1)
    log("wrote", a.out)
    print("SYSBENCH4_DONE", flush=True)


if __name__ == "__main__":
    main()
