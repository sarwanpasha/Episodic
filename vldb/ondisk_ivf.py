#!/usr/bin/env python3
"""A disk-resident inverted index from an established library.

FAISS keeps the coarse quantizer and the codebook in memory and memory-maps
the inverted lists from a file.  The page cache for that file is dropped
before every measured query, so list reads reach the device.  This stands in
for a graph-on-disk index, which has no build for this Python.
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = "."
sys.path.insert(0, os.path.join(ROOT, "vldb"))
from sysbench import peak_rss_mb, log  # noqa: E402
from sysbench2 import load_stream, set_threads  # noqa: E402


def main():
    import faiss
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nq", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--nprobes", default="1,4,16,64")
    ap.add_argument("--build-threads", type=int, default=1, dest="build_threads")
    ap.add_argument("--workdir", default=os.path.join(ROOT, "vldb/idx9m/ondisk"))
    a = ap.parse_args()
    V, Q, ev, gold = load_stream(a.stream, a.limit, a.nq)
    N, D = V.shape
    os.makedirs(a.workdir, exist_ok=True)
    Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
    set_threads(a.build_threads)
    t = time.time()
    ix = faiss.IndexIVFPQ(faiss.IndexFlatIP(D), D, a.nlist, a.P, 8, faiss.METRIC_INNER_PRODUCT)
    sel = np.sort(np.random.default_rng(0).choice(N, min(N, max(50 * a.nlist, 100000)), replace=False))
    ix.train(Vf[sel])
    path = os.path.join(a.workdir, "lists_%d.ivfdata" % N)
    if os.path.exists(path):
        os.remove(path)
    inv = faiss.OnDiskInvertedLists(a.nlist, ix.code_size, path)
    ix.replace_invlists(inv)
    for lo in range(0, N, 500000):
        ix.add(Vf[lo:lo + 500000])
    bs = time.time() - t
    del Vf
    set_threads(1)
    disk = os.path.getsize(path)
    resident = 4 * a.nlist * D + 4 * 256 * D + 16 * a.nlist
    fd = os.open(path, os.O_RDONLY)
    out = []
    for npb in [int(x) for x in a.nprobes.split(",")]:
        ix.nprobe = npb
        lat, hits = [], 0
        for i in range(Q.shape[0]):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            q = Q[i].reshape(1, -1).astype(np.float32)
            t0 = time.perf_counter(); _, I = ix.search(q, 10)
            lat.append((time.perf_counter() - t0) * 1000)
            if any(int(ev[j]) in gold[i] for j in I[0] if j >= 0):
                hits += 1
        lat = np.array(lat)
        out.append(dict(name="ondisk-ivfpq-P%d-nl%d-np%d" % (a.P, a.nlist, npb), N=int(N), nq=int(Q.shape[0]),
                        resident_B_per_event=resident / float(N), disk_B_per_event=disk / float(N),
                        bytes_scanned_per_query=float(npb) * disk / a.nlist,
                        recall_at_k=hits / float(Q.shape[0]), build_s=bs, peak_rss_MB=peak_rss_mb(),
                        lat_ms_p50=float(np.percentile(lat, 50)), lat_ms_p95=float(np.percentile(lat, 95)),
                        lat_ms_p99=float(np.percentile(lat, 99))))
        r = out[-1]
        log("  %-30s res %.2f B/ev disk %.1f B/ev rec %.3f p50 %.2f p99 %.2f"
            % (r["name"], r["resident_B_per_event"], r["disk_B_per_event"], r["recall_at_k"], r["lat_ms_p50"], r["lat_ms_p99"]))
        json.dump(out, open(a.out, "w"), indent=1)
    print("ONDISK_DONE", flush=True)


if __name__ == "__main__":
    main()
