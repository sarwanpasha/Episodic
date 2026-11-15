#!/usr/bin/env python3
"""Per-insert latency of single appends to flat and scalar-quantized indexes."""
import argparse, json, time
import numpy as np
import faiss

ap = argparse.ArgumentParser()
ap.add_argument("--meta", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", type=int, default=8900000)
ap.add_argument("--n", type=int, default=6000)
a = ap.parse_args()
m = json.load(open(a.meta))
N, D = m["N"], m["D"]
V = np.memmap(m["vectors"], dtype=np.float16, mode="r", shape=(N, D))
X = np.ascontiguousarray(V[a.base:a.base + a.n], dtype=np.float32)
res = {}
for kind in ("flat", "sq8"):
    ix = faiss.IndexFlatIP(D) if kind == "flat" else faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    if kind == "sq8":
        ix.train(np.ascontiguousarray(V[:200000], dtype=np.float32))
    for s in range(0, a.base, 500000):
        ix.add(np.ascontiguousarray(V[s:min(s + 500000, a.base)], dtype=np.float32))
    lat = np.zeros(a.n)
    for i in range(a.n):
        t = time.perf_counter()
        ix.add(X[i:i + 1])
        lat[i] = time.perf_counter() - t
    top = np.sort(lat)[::-1]
    o = {"n": a.n, "first_ms": 1e3 * lat[0], "max_ms": 1e3 * lat.max(), "argmax": int(lat.argmax()),
         "median_us": 1e6 * float(np.median(lat)), "p99_us": 1e6 * float(np.quantile(lat, 0.99)),
         "mean_us": 1e6 * float(lat.mean()), "mean_without_max_us": 1e6 * float((lat.sum() - lat.max()) / (a.n - 1)),
         "top5_ms": [1e3 * float(v) for v in top[:5]], "over_1ms": int((lat > 1e-3).sum()),
         "rate_all": float(a.n / lat.sum()), "rate_without_max": float((a.n - 1) / (lat.sum() - lat.max()))}
    res[kind] = o
    print(kind, json.dumps(o), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    del ix
print("PROFILE_DONE", flush=True)
