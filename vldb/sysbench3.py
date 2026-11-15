#!/usr/bin/env python3
"""Recall at the full query budget, and multi-tenant concurrency.

Two measurements the earlier harness could not make.  Recall is re-run over
every question with a Wilson interval, because at 200 questions the standard
error is wider than the gaps being compared.  The tenant mode places k
independent indexes over disjoint slices of one stream on a single machine and
drives them at once, which is where a residency argument has to pay off: the
cheaper a tenant is to hold, the more of them a machine serves before its tail
gives way.
"""
import argparse, json, math, os, sys, threading, time
import numpy as np

ROOT = "."
sys.path.insert(0, os.path.join(ROOT, "vldb"))
sys.path.insert(0, ROOT)
from sysbench import make, peak_rss_mb, log  # noqa: E402
from sysbench2 import load_stream, set_threads  # noqa: E402


def wilson(hits, n, z=1.96):
    """Score interval: honest at the small counts this benchmark produces."""
    if n == 0:
        return (0.0, 0.0)
    p = hits / float(n)
    d = 1.0 + z * z / n
    c = p + z * z / (2.0 * n)
    r = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((c - r) / d, (c + r) / d)


def recall_hits(idx, Q, gold, ev, k):
    hits = 0
    for i in range(Q.shape[0]):
        ids = idx.search(Q[i], k)
        if any(int(ev[t]) in gold[i] for t in ids if 0 <= t < len(ev)):
            hits += 1
    return hits


def mode_recall(a, V, Q, ev, gold, specs, D):
    N = V.shape[0]
    Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
    out = []
    for sp in specs:
        idx = make(sp, D)
        set_threads(a.build_threads)
        t = time.time(); idx.build(Vf); bs = time.time() - t
        set_threads(1)
        h = recall_hits(idx, Q, gold, ev, a.k)
        n = int(Q.shape[0])
        lo, hi = wilson(h, n)
        out.append(dict(name=idx.name, family=idx.family, N=int(N), nq=n,
                        hits=int(h), recall_at_k=h / float(n),
                        ci95_lo=lo, ci95_hi=hi, build_s=bs))
        log("  %-22s rec %.4f  [%.4f, %.4f]  (%d/%d)"
            % (idx.name, h / float(n), lo, hi, h, n))
        del idx
    return out


def mode_tenants(a, V, Q, ev, gold, specs, D):
    """k independent indexes over disjoint slices, driven at the same time."""
    N = V.shape[0]
    k = a.tenants
    per = a.per_tenant if a.per_tenant else N // k
    assert per * k <= N, (per, k, N)
    out = []
    for sp in specs:
        idxs, resident = [], 0
        t0 = time.time()
        for j in range(k):
            lo = j * per
            chunk = np.ascontiguousarray(
                np.asarray(V[lo:lo + per]).astype(np.float32))
            ix = make(sp, D)
            set_threads(a.build_threads)
            ix.build(chunk)
            set_threads(1)
            idxs.append(ix)
            resident += ix.predicted(per, D)
            del chunk
        build_s = time.time() - t0

        lat = [[] for _ in range(k)]
        counts = [0] * k
        stop = time.time() + a.qps_seconds

        def worker(j):
            i = j
            while time.time() < stop:
                t = time.perf_counter()
                idxs[j].search(Q[i % Q.shape[0]], a.k)
                lat[j].append((time.perf_counter() - t) * 1000.0)
                i += 1
                counts[j] += 1

        th = [threading.Thread(target=worker, args=(j,)) for j in range(k)]
        s = time.time()
        for x in th:
            x.start()
        for x in th:
            x.join()
        el = time.time() - s
        allat = np.array([v for L in lat for v in L])
        per_t = [dict(tenant=j, n=counts[j],
                      p50=float(np.percentile(lat[j], 50)),
                      p95=float(np.percentile(lat[j], 95)),
                      p99=float(np.percentile(lat[j], 99)))
                 for j in range(k) if lat[j]]
        out.append(dict(spec=sp, name=idxs[0].name, tenants=k,
                        events_per_tenant=int(per),
                        resident_B_total=int(resident),
                        resident_B_per_event=resident / float(per * k),
                        peak_rss_MB=peak_rss_mb(), build_s=build_s,
                        agg_qps=sum(counts) / el,
                        p50=float(np.percentile(allat, 50)),
                        p95=float(np.percentile(allat, 95)),
                        p99=float(np.percentile(allat, 99)),
                        per_tenant=per_t))
        r = out[-1]
        log("  %-18s k=%2d  agg_qps %9.1f  p50 %8.3f  p99 %8.3f  rss %dMB"
            % (r["name"], k, r["agg_qps"], r["p50"], r["p99"], r["peak_rss_MB"]))
        del idxs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="recall", choices=["recall", "tenants"])
    ap.add_argument("--stream", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nq", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tenants", type=int, default=8)
    ap.add_argument("--per-tenant", type=int, default=0, dest="per_tenant")
    ap.add_argument("--qps-seconds", type=int, default=20, dest="qps_seconds")
    ap.add_argument("--build-threads", type=int, default=1, dest="build_threads")
    a = ap.parse_args()

    V, Q, ev, gold = load_stream(a.stream, a.limit, a.nq)
    N, D = V.shape
    log("stream", a.stream, (N, D), "queries", Q.shape[0], "mode", a.mode)
    specs = json.load(open(a.specs))
    if a.mode == "recall":
        res = mode_recall(a, V, Q, ev, gold, specs, D)
    else:
        res = mode_tenants(a, V, Q, ev, gold, specs, D)
    json.dump(res, open(a.out, "w"), indent=1)
    log("wrote", a.out)
    print("SYSBENCH3_DONE", flush=True)


if __name__ == "__main__":
    main()
