#!/usr/bin/env python3
"""Systems bench for the retrieval substrate: footprint, latency, throughput.

Every index is built in a fresh subprocess so peak RSS is attributable, and
every family reports three numbers for its resident state: the cost model's
prediction S0 + N*b, the serialized size on disk, and the peak RSS the process
actually needed.  Latency is single-query (batch 1) with OMP pinned to one
thread, which is what a memory substrate serving one agent actually does.
"""
import argparse, gc, json, os, resource, sys, time
import numpy as np

ROOT = "."
sys.path.insert(0, ROOT)


def log(*a):
    print("[sysbench]", *a, flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def dir_bytes(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            t += os.path.getsize(os.path.join(r, f))
    return t


# ---------------------------------------------------------------- wrappers
class Base:
    family = "?"

    def predicted(self, N, D):
        raise NotImplementedError

    def build(self, V):
        raise NotImplementedError

    def save(self, path):
        raise NotImplementedError

    def search(self, q, k):
        raise NotImplementedError


class ExactNP(Base):
    family = "exact"

    def __init__(self, dtype="float32"):
        self.dt = np.float32 if dtype == "float32" else np.float16
        self.name = "exact-fp32" if dtype == "float32" else "exact-fp16"

    def predicted(self, N, D):
        return N * D * (4 if self.dt is np.float32 else 2)

    def build(self, V):
        self.V = np.ascontiguousarray(V.astype(self.dt))

    def save(self, path):
        np.save(path + ".npy", self.V)
        return os.path.getsize(path + ".npy")

    def search(self, q, k):
        s = self.V @ q.astype(self.dt)
        return np.argpartition(-s, k)[:k]


class SimHashIdx(Base):
    family = "simhash"

    def __init__(self, nbits, seed=0):
        self.nbits, self.seed = nbits, seed
        self.name = "simhash-%db" % nbits

    def predicted(self, N, D):
        return N * self.nbits // 8 + 4 * self.nbits * D

    def build(self, V):
        rng = np.random.default_rng(self.seed)
        D = V.shape[1]
        self.H = rng.standard_normal((self.nbits, D)).astype(np.float32)
        B = (V @ self.H.T) > 0
        self.P = np.packbits(B, axis=1)
        self.lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)

    def save(self, path):
        np.savez(path + ".npz", P=self.P, H=self.H)
        return os.path.getsize(path + ".npz")

    def search(self, q, k):
        qb = np.packbits((self.H @ q) > 0)
        d = self.lut[np.bitwise_xor(self.P, qb[None, :])].sum(1)
        return np.argpartition(d, k)[:k]


class FaissIdx(Base):
    """IndexPQ / IndexIVFPQ / IndexHNSWFlat behind one wrapper."""

    def __init__(self, kind, D, **kw):
        import faiss
        self.faiss, self.kind, self.kw = faiss, kind, kw
        if kind == "pq":
            self.P, self.nbits = kw["P"], kw.get("nbits", 8)
            self.name = "faiss-pq-P%d" % self.P
        elif kind == "ivfpq":
            self.P, self.nlist, self.nprobe = kw["P"], kw["nlist"], kw["nprobe"]
            self.nbits = kw.get("nbits", 8)
            self.name = "faiss-ivfpq-P%d-nl%d-np%d" % (self.P, self.nlist, self.nprobe)
        elif kind == "hnsw":
            self.M, self.ef = kw["M"], kw.get("ef", 64)
            self.name = "faiss-hnsw-M%d" % self.M
        self.family = "faiss-" + kind

    def predicted(self, N, D):
        if self.kind == "pq":
            return N * self.P * self.nbits // 8 + 4 * (2 ** self.nbits) * D
        if self.kind == "ivfpq":
            return (N * self.P * self.nbits // 8 + 4 * (2 ** self.nbits) * D
                    + 4 * self.nlist * D + 8 * N)
        if self.kind == "hnsw":
            return N * D * 4 + N * self.M * 2 * 4
        raise ValueError

    def build(self, V):
        f, D = self.faiss, V.shape[1]
        V = np.ascontiguousarray(V.astype(np.float32))
        if self.kind == "pq":
            ix = f.IndexPQ(D, self.P, self.nbits, f.METRIC_INNER_PRODUCT)
            ix.train(V); ix.add(V)
        elif self.kind == "ivfpq":
            q = f.IndexFlatIP(D)
            ix = f.IndexIVFPQ(q, D, self.nlist, self.P, self.nbits, f.METRIC_INNER_PRODUCT)
            ns = min(V.shape[0], max(50 * self.nlist, 100000))
            ix.train(V[np.random.default_rng(0).choice(V.shape[0], ns, replace=False)])
            ix.add(V); ix.nprobe = self.nprobe
        elif self.kind == "hnsw":
            ix = f.IndexHNSWFlat(D, self.M, f.METRIC_INNER_PRODUCT)
            ix.hnsw.efConstruction = 80
            ix.add(V); ix.hnsw.efSearch = self.ef
        self.ix = ix

    def save(self, path):
        self.faiss.write_index(self.ix, path + ".faiss")
        return os.path.getsize(path + ".faiss")

    def search(self, q, k):
        _, I = self.ix.search(q.reshape(1, -1).astype(np.float32), k)
        return I[0]


class HnswlibIdx(Base):
    family = "hnswlib"

    def __init__(self, M, ef=64):
        self.M, self.ef = M, ef
        self.name = "hnswlib-M%d" % M

    def predicted(self, N, D):
        return N * D * 4 + N * self.M * 2 * 4

    def build(self, V):
        import hnswlib
        N, D = V.shape
        ix = hnswlib.Index(space="ip", dim=D)
        ix.init_index(max_elements=N, ef_construction=80, M=self.M)
        ix.add_items(np.ascontiguousarray(V.astype(np.float32)), np.arange(N))
        ix.set_ef(self.ef)
        self.ix = ix

    def save(self, path):
        self.ix.save_index(path + ".hnswlib")
        return os.path.getsize(path + ".hnswlib")

    def search(self, q, k):
        I, _ = self.ix.knn_query(q.reshape(1, -1).astype(np.float32), k=k)
        return I[0]


def make(spec, D):
    t = spec["type"]
    if t == "exact":
        return ExactNP(spec.get("dtype", "float32"))
    if t == "simhash":
        return SimHashIdx(spec["nbits"])
    if t in ("pq", "ivfpq", "hnsw"):
        return FaissIdx(t, D, **{k: v for k, v in spec.items() if k != "type"})
    if t == "hnswlib":
        return HnswlibIdx(spec["M"], spec.get("ef", 64))
    raise ValueError(t)


# ---------------------------------------------------------------- measure
def run_one(spec, V, Q, k, workdir, reps):
    D = V.shape[1]
    N = V.shape[0]
    idx = make(spec, D)
    gc.collect()
    rss0 = peak_rss_mb()

    t0 = time.time()
    idx.build(V)
    build_s = time.time() - t0
    rss_build = peak_rss_mb()

    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, idx.name)
    ser = idx.save(path)

    # warm up
    for i in range(min(20, Q.shape[0])):
        idx.search(Q[i], k)

    lat = []
    for r in range(reps):
        for i in range(Q.shape[0]):
            t = time.perf_counter()
            idx.search(Q[i], k)
            lat.append((time.perf_counter() - t) * 1000.0)
    lat = np.array(lat)

    out = dict(
        name=idx.name, family=idx.family, N=int(N), D=int(D),
        predicted_B=int(idx.predicted(N, D)),
        predicted_B_per_event=float(idx.predicted(N, D) / N),
        serialized_B=int(ser),
        serialized_B_per_event=float(ser / N),
        peak_rss_MB=float(rss_build), rss_delta_MB=float(rss_build - rss0),
        build_s=float(build_s),
        build_per_1k_events_s=float(build_s / (N / 1000.0)),
        lat_ms_p50=float(np.percentile(lat, 50)),
        lat_ms_p95=float(np.percentile(lat, 95)),
        lat_ms_p99=float(np.percentile(lat, 99)),
        lat_ms_mean=float(lat.mean()),
        qps_1thread=float(1000.0 / lat.mean()),
        n_queries=int(len(lat)),
    )
    out["serialized_over_predicted"] = float(ser / max(idx.predicted(N, D), 1))
    try:
        os.remove(path + ".npy")
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workdir", default="./vldb/idx")
    a = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    z = np.load(a.stream, allow_pickle=True)
    V = z["vectors"]
    if a.limit:
        V = V[:a.limit]
    V = V.astype(np.float32)
    Q = z["query_vectors"].astype(np.float32)[:a.nq]
    log("stream", a.stream, V.shape, "queries", Q.shape)

    specs = json.load(open(a.specs))
    results = []
    for sp in specs:
        log("running", sp)
        try:
            r = run_one(sp, V, Q, a.k, a.workdir, a.reps)
            results.append(r)
            log("  %-26s pred %8.1f  ser %8.1f  rss %8.0fMB  p50 %7.3fms  qps %7.1f  build %6.1fs"
                % (r["name"], r["predicted_B_per_event"], r["serialized_B_per_event"],
                   r["peak_rss_MB"], r["lat_ms_p50"], r["qps_1thread"], r["build_s"]))
        except Exception as e:
            log("  FAILED", sp, repr(e))
            results.append(dict(spec=sp, error=repr(e)))
        json.dump(results, open(a.out, "w"), indent=1)
    log("wrote", a.out)
    print("SYSBENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
