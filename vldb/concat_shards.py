import json, os, sys, numpy as np
ROOT = "."
OUTD = os.path.join(ROOT, "stream/msmarco")
OUT = os.path.join(ROOT, "stream/msmarco_vectors.f16")
META = os.path.join(ROOT, "stream/msmarco_meta.json")
parts = sorted(f for f in os.listdir(OUTD) if f.startswith("part_") and f.endswith(".npy"))
print("parts", len(parts), flush=True)
N = 0; D = None
with open(OUT + ".tmp", "wb", buffering=1024 * 1024) as fo:
    for p in parts:
        a = np.load(os.path.join(OUTD, p), mmap_mode="r")
        if D is None: D = int(a.shape[1])
        assert int(a.shape[1]) == D, (p, a.shape)
        step = 100000
        for lo in range(0, a.shape[0], step):
            fo.write(np.ascontiguousarray(a[lo:lo + step], dtype=np.float16).tobytes())
        N += int(a.shape[0])
        print("wrote", p, a.shape, "cum", N, flush=True)
        del a
os.replace(OUT + ".tmp", OUT)
sz = os.path.getsize(OUT)
assert sz == N * D * 2, (sz, N, D)
json.dump(dict(N=N, D=D, dtype="float16", vectors=OUT), open(META, "w"), indent=1)
print("CONCAT_OK", N, D, sz, flush=True)
