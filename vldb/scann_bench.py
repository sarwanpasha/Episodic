#!/usr/bin/env python3
"""ScaNN (partitioning tree with anisotropic hashing) on a stream.

Run with the interpreter that has scann installed. Queries and labeled events
are read from files written by the main interpreter (see sc.slurm), so this
script needs only numpy and scann.
"""
import argparse, json, math, os, shutil, time
import numpy as np
import scann

K = 10


def log(*a):
    print("[scann]", *a, flush=True)


def wilson(h, n, z=1.96):
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - w, c + w]


def mcnemar(ref, alt):
    n01, n10 = int((ref & ~alt).sum()), int((~ref & alt).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1))
    return n01, n10, float(min(1.0, 2 * tail / 2 ** n))


def hits(I, G):
    return np.array([bool(np.isin(I[i], G[i]).any()) for i in range(len(G))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--prep", required=True, help="directory with q.npy and g.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--leaves", type=int, default=4096)
    ap.add_argument("--dpb", type=int, default=6, help="dimensions per block; 768/6 blocks of 4 bits = 64 bytes")
    ap.add_argument("--nlat", type=int, default=200)
    a = ap.parse_args()
    m = json.load(open(a.meta))
    N, D = m["N"], m["D"]
    Vm = np.memmap(m["vectors"], dtype=np.float16, mode="r", shape=(N, D))
    if a.limit:
        N = min(N, a.limit)
    Q = np.load(os.path.join(a.prep, "q.npy")).astype(np.float32)
    G = [np.array(g, dtype=np.int64) for g in json.load(open(os.path.join(a.prep, "g.json")))]
    nq = len(Q)
    V = np.empty((N, D), np.float32)
    bs = np.full((nq, K), -np.inf, np.float32)
    bi = np.full((nq, K), -1, np.int64)
    for s in range(0, N, 250000):
        x = np.ascontiguousarray(Vm[s:min(s + 250000, N)], dtype=np.float32)
        V[s:s + len(x)] = x
        S = Q @ x.T
        idx = np.argpartition(-S, K - 1, axis=1)[:, :K]
        cs = np.concatenate([bs, np.take_along_axis(S, idx, 1)], 1)
        ci = np.concatenate([bi, idx + s], 1)
        o = np.argsort(-cs, 1)[:, :K]
        bs, bi = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)
    exh = hits(bi, G)
    log("loaded", N, "exact recall %.4f" % exh.mean())
    res = {"meta": a.meta, "N": N, "nq": nq, "scann": getattr(scann, "__version__", "?"), "rows": []}
    for reorder in (0, 100):
        t = time.time()
        b = scann.scann_ops_pybind.builder(V, K, "dot_product").tree(
            num_leaves=a.leaves, num_leaves_to_search=16, training_sample_size=min(N, 204800)).score_ah(
            a.dpb, anisotropic_quantization_threshold=0.2)
        if reorder:
            b = b.reorder(reorder)
        s = b.build()
        build_s = time.time() - t
        d = a.out + ".idx"
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        nb = None
        try:
            s.serialize(d)
            sizes = {f: os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)}
            log("serialized", sizes)
            nb = sum(v for f, v in sizes.items() if reorder or f != "dataset.npy")
        except Exception as e:
            log("serialize failed", repr(e)[:200])
        shutil.rmtree(d, ignore_errors=True)
        for leaves in (16, 64, 256):
            kw = dict(leaves_to_search=leaves, final_num_neighbors=K)
            if reorder:
                kw["pre_reorder_num_neighbors"] = reorder
            fn = getattr(s, "search_batched_parallel", s.search_batched)
            I, _ = fn(Q, **kw)
            I = np.asarray(I).astype(np.int64)
            lat = []
            for i in range(min(nq, a.nlat)):
                t0 = time.perf_counter()
                s.search(Q[i], **kw)
                lat.append(time.perf_counter() - t0)
            h = hits(I, G)
            ov = float(np.mean([len(np.intersect1d(I[i], bi[i])) / K for i in range(nq)]))
            n01, n10, p = mcnemar(exh, h)
            r = dict(name="scann_ah%s_leaves%d" % ("_reorder%d" % reorder if reorder else "", leaves),
                     recall=float(h.mean()), ci=wilson(int(h.sum()), nq), ann_recall=ov, exact_only=n01,
                     design_only=n10, mcnemar_p=p, bytes_per_event=(nb / N if nb else None),
                     p50_ms=1e3 * float(np.median(lat)), mean_ms=1e3 * float(np.mean(lat)), build_s=build_s,
                     hits="".join("1" if v else "0" for v in h))
            res["rows"].append(r)
            json.dump(res, open(a.out, "w"))
            log("%-28s rec %.4f ann %.4f p %.3g B/ev %s p50 %.3f ms" % (r["name"], r["recall"], ov, p, r["bytes_per_event"], r["p50_ms"]))
        del s
    print("SCANN_DONE", flush=True)


if __name__ == "__main__":
    main()
