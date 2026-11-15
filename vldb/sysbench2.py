#!/usr/bin/env python3
"""Recall, saturation throughput, ingestion and a disk-resident design.

Adds to sysbench.py the three things a matched comparison needs: recall@10 on
the gold labels, QPS with many threads rather than one, and an ingestion
profile.  Also reads the memmap-backed 9M stream, and implements a design
where product-quantized codes stay resident while the fp32 payload lives on
NVMe and is read back only for the shortlist, which is the two-axis accounting
expressed as a system.
"""
import argparse, json, os, sys, threading, time
import numpy as np

ROOT = "."
sys.path.insert(0, os.path.join(ROOT, "vldb"))
sys.path.insert(0, ROOT)
from sysbench import make, peak_rss_mb, log  # noqa: E402


# ------------------------------------------------------------------ loading
def load_stream(path, limit=0, nq=200):
    """Accepts either the original .npz or a meta.json describing a memmap."""
    if path.endswith(".json"):
        m = json.load(open(path))
        N, D = m["N"], m["D"]
        V = np.memmap(m["vectors"], dtype=np.float16, mode="r", shape=(N, D))
        ev = np.load(m["ev_sess"])
        Q = np.load(m["query_vectors"]).astype(np.float32)
        gold = np.load(m["q_gold_sess"], allow_pickle=True)
    else:
        z = np.load(path, allow_pickle=True)
        V = z["vectors"]
        ev = z["ev_sess"].astype(np.int32)
        Q = z["query_vectors"].astype(np.float32)
        gold = z["q_gold_sess"]
    if limit:
        V = V[:limit]
        ev = ev[:limit]
    return V, Q[:nq], ev, [set(np.asarray(g).tolist()) for g in gold][:nq]


def set_threads(n):
    """Build may use the whole node; measurement must not."""
    try:
        import faiss
        faiss.omp_set_num_threads(int(n))
    except Exception:
        pass
    return int(n)


# ------------------------------------------------------------------ metrics
def recall_at_k(idx, Q, gold, ev, k):
    hit = 0
    for i in range(Q.shape[0]):
        ids = idx.search(Q[i], k)
        if any(int(ev[t]) in gold[i] for t in ids if 0 <= t < len(ev)):
            hit += 1
    return hit / float(Q.shape[0])


def qps_threads(idx, Q, k, nthreads, seconds):
    stop = time.time() + seconds
    counts = [0] * nthreads

    def worker(t):
        n, i = 0, t
        while time.time() < stop:
            idx.search(Q[i % Q.shape[0]], k)
            i += nthreads
            n += 1
        counts[t] = n

    th = [threading.Thread(target=worker, args=(t,)) for t in range(nthreads)]
    t0 = time.time()
    for x in th:
        x.start()
    for x in th:
        x.join()
    el = time.time() - t0
    return sum(counts) / el


def ingest_profile(spec, V, D, nbatch=8):
    """Rebuild cost as the stream grows: how long to have an index over the
    first m events, for m on a geometric ladder."""
    N = V.shape[0]
    pts = [int(N * (i + 1) / nbatch) for i in range(nbatch)]
    out = []
    for m in pts:
        idx = make(spec, D)
        chunk = np.ascontiguousarray(V[:m].astype(np.float32))
        t = time.time()
        idx.build(chunk)
        el = time.time() - t
        out.append(dict(n=m, build_s=el, events_per_s=m / max(el, 1e-9)))
        del idx, chunk
    return out


# ------------------------------------------------------- disk-resident design
class DiskPQ:
    """PQ codes resident, fp32 payload on NVMe, shortlist reranked from disk.

    The page cache is dropped before each measured query so the rerank really
    touches the device, which is what makes bytes-scanned a cost rather than a
    bookkeeping entry.
    """
    family = "diskpq"

    def __init__(self, P, rerank, payload):
        self.P, self.rerank, self.payload = P, rerank, payload
        self.name = "diskpq-P%d-r%d" % (P, rerank)

    def predicted(self, N, D):
        return N * self.P + 4 * 256 * D          # codes + codebook, payload exempt

    def build(self, V):
        import faiss
        self.D = V.shape[1]
        self.N = V.shape[0]
        Vf = np.ascontiguousarray(V.astype(np.float32))
        ix = faiss.IndexPQ(self.D, self.P, 8, faiss.METRIC_INNER_PRODUCT)
        ix.train(Vf)
        ix.add(Vf)
        self.ix = ix
        if not os.path.exists(self.payload):
            mm = np.memmap(self.payload, dtype=np.float32, mode="w+",
                           shape=(self.N, self.D))
            step = 500_000
            for lo in range(0, self.N, step):
                mm[lo:lo + step] = Vf[lo:lo + step]
            mm.flush()
            del mm
        self.fd = os.open(self.payload, os.O_RDONLY)
        self.row = self.D * 4

    def drop_cache(self):
        try:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass

    def save(self, path):
        import faiss
        faiss.write_index(self.ix, path + ".faiss")
        return os.path.getsize(path + ".faiss")

    def search(self, q, k):
        _, I = self.ix.search(q.reshape(1, -1).astype(np.float32), self.rerank)
        cand = [int(x) for x in I[0] if x >= 0]
        best, scored = [], []
        for c in cand:
            b = os.pread(self.fd, self.row, c * self.row)
            v = np.frombuffer(b, dtype=np.float32)
            scored.append((float(v @ q), c))
        scored.sort(reverse=True)
        return [c for _, c in scored[:k]]

    def bytes_scanned(self):
        return self.rerank * self.row


# ------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="bench", choices=["bench", "ingest", "disk"])
    ap.add_argument("--stream", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--qps-seconds", type=int, default=10, dest="qps_seconds")
    ap.add_argument("--build-threads", type=int, default=1, dest="build_threads")
    ap.add_argument("--workdir", default=os.path.join(ROOT, "vldb/idx"))
    a = ap.parse_args()

    V, Q, ev, gold = load_stream(a.stream, a.limit, a.nq)
    N, D = V.shape
    log("stream", a.stream, (N, D), "queries", Q.shape[0])
    specs = json.load(open(a.specs))
    os.makedirs(a.workdir, exist_ok=True)
    res = []

    for sp in specs:
        log("running", sp)
        try:
            if a.mode == "ingest":
                r = dict(spec=sp, profile=ingest_profile(sp, V, D))
                res.append(r)
                log("  ingest", sp, r["profile"][-1])
            elif a.mode == "disk":
                idx = DiskPQ(sp["P"], sp["rerank"],
                             os.path.join(a.workdir, "payload_%d.f32" % N))
                Vf = np.asarray(V)
                t = time.time(); idx.build(Vf); bs = time.time() - t
                idx.drop_cache()
                lat = []
                for i in range(Q.shape[0]):
                    t0 = time.perf_counter(); idx.search(Q[i], a.k)
                    lat.append((time.perf_counter() - t0) * 1000)
                rec = recall_at_k(idx, Q, gold, ev, a.k)
                res.append(dict(name=idx.name, family=idx.family, N=int(N),
                                predicted_B_per_event=idx.predicted(N, D) / N,
                                bytes_scanned_per_query=idx.bytes_scanned(),
                                recall_at_k=rec, build_s=bs,
                                lat_ms_p50=float(np.percentile(lat, 50)),
                                lat_ms_p95=float(np.percentile(lat, 95)),
                                lat_ms_p99=float(np.percentile(lat, 99))))
                log("  %-18s pred %7.1f  scan %8d  rec %.3f  p50 %7.2fms"
                    % (idx.name, idx.predicted(N, D) / N, idx.bytes_scanned(),
                       rec, np.percentile(lat, 50)))
            else:
                idx = make(sp, D)
                Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
                set_threads(a.build_threads)
                try:
                    idx.ix.set_num_threads(a.build_threads)
                except Exception:
                    pass
                t = time.time(); idx.build(Vf); bs = time.time() - t
                set_threads(1)
                try:
                    idx.ix.set_num_threads(1)
                except Exception:
                    pass
                path = os.path.join(a.workdir, idx.name)
                ser = idx.save(path)
                for i in range(min(20, Q.shape[0])):
                    idx.search(Q[i], a.k)
                lat = []
                for _ in range(a.reps):
                    for i in range(Q.shape[0]):
                        t0 = time.perf_counter(); idx.search(Q[i], a.k)
                        lat.append((time.perf_counter() - t0) * 1000)
                rec = recall_at_k(idx, Q, gold, ev, a.k)
                qt = qps_threads(idx, Q, a.k, a.threads, a.qps_seconds)
                lat = np.array(lat)
                res.append(dict(name=idx.name, family=idx.family, N=int(N), D=int(D),
                                predicted_B_per_event=idx.predicted(N, D) / N,
                                serialized_B_per_event=ser / N,
                                serialized_over_predicted=ser / max(idx.predicted(N, D), 1),
                                peak_rss_MB=peak_rss_mb(), build_s=bs,
                                recall_at_k=rec,
                                lat_ms_p50=float(np.percentile(lat, 50)),
                                lat_ms_p95=float(np.percentile(lat, 95)),
                                lat_ms_p99=float(np.percentile(lat, 99)),
                                qps_1thread=float(1000.0 / lat.mean()),
                                qps_nthread=float(qt), threads=a.threads))
                r = res[-1]
                log("  %-22s pred %8.1f ser %8.1f rec %.3f p50 %7.3fms qps1 %7.1f qps%d %8.1f"
                    % (r["name"], r["predicted_B_per_event"], r["serialized_B_per_event"],
                       r["recall_at_k"], r["lat_ms_p50"], r["qps_1thread"],
                       a.threads, r["qps_nthread"]))
        except Exception as e:
            log("  FAILED", sp, repr(e))
            res.append(dict(spec=sp, error=repr(e)))
        json.dump(res, open(a.out, "w"), indent=1)
    log("wrote", a.out)
    print("SYSBENCH2_DONE", flush=True)


if __name__ == "__main__":
    main()
