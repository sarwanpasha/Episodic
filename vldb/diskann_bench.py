#!/usr/bin/env python3
"""DiskANN on the same stream, built and searched through diskannpy.

Runs in its own temporary interpreter because the library has no build for
the cluster's Python.  It reads the stream files directly, so it shares no
code with the other harnesses beyond the file formats.  Vectors are unit
norm, so L2 ranking equals inner-product ranking.
"""
import argparse, json, os, resource, time
import numpy as np
import diskannpy as dap


def log(*a):
    print("[diskann]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["build", "search"])
    ap.add_argument("--stream", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nq", type=int, default=500)
    ap.add_argument("--pq-bytes", type=int, default=64, dest="pq_bytes")
    ap.add_argument("--degree", type=int, default=32)
    ap.add_argument("--build-L", type=int, default=64, dest="build_L")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--build-mem-gb", type=float, default=180.0, dest="build_mem")
    ap.add_argument("--Ls", default="16,32,64,128")
    ap.add_argument("--variant", default="single", choices=["single", "batch"])
    ap.add_argument("--search-threads", type=int, default=1, dest="sthreads")
    a = ap.parse_args()
    if a.dir == "LOCAL":
        a.dir = os.environ["DK_LOCAL"]
    m = json.load(open(a.stream))
    N, D = m["N"], m["D"]
    V = np.memmap(m["vectors"], dtype=np.float16, mode="r", shape=(N, D))
    if a.limit:
        N = a.limit
    os.makedirs(a.dir, exist_ok=True)
    if a.mode == "build":
        X = np.ascontiguousarray(np.asarray(V[:N]).astype(np.float32))
        t = time.time()
        dap.build_disk_index(data=X, distance_metric="l2", index_directory=a.dir,
                             complexity=a.build_L, graph_degree=a.degree,
                             search_memory_maximum=N * a.pq_bytes / float(1 << 30),
                             build_memory_maximum=a.build_mem, num_threads=a.threads,
                             pq_disk_bytes=0, vector_dtype=np.float32, index_prefix="ann")
        bs = time.time() - t
        files = {f: os.path.getsize(os.path.join(a.dir, f)) for f in sorted(os.listdir(a.dir))}
        json.dump(dict(N=int(N), D=int(D), build_s=bs, files=files,
                       peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                  open(a.out, "w"), indent=1)
        log("built", N, "in", round(bs, 1), "s", files)
        print("DISKANN_BUILD_DONE", flush=True)
        return
    ev = np.load(m["ev_sess"])
    Q = np.load(m["query_vectors"]).astype(np.float32)[:a.nq]
    gold = [set(g) for g in json.load(open(os.path.join(os.path.dirname(m["q_gold_sess"]), "q_gold.json")))][:a.nq]
    ix = dap.StaticDiskIndex(index_directory=a.dir, num_threads=a.sthreads, num_nodes_to_cache=0,
                             distance_metric="l2", vector_dtype=np.float32, dimensions=D,
                             index_prefix="ann")
    files = {f: os.path.getsize(os.path.join(a.dir, f)) for f in sorted(os.listdir(a.dir))}
    out = []
    for L in [int(x) for x in a.Ls.split(",")]:
        lat, hits = [], 0
        for i in range(Q.shape[0]):
            t0 = time.perf_counter()
            if a.variant == "single":
                r = ix.search(Q[i], k_neighbors=10, complexity=L, beam_width=4)
            else:
                rb = ix.batch_search(Q[i:i + 1], k_neighbors=10, complexity=L, num_threads=1, beam_width=4)
                r = ((rb.identifiers if hasattr(rb, "identifiers") else rb[0])[0],)
            lat.append((time.perf_counter() - t0) * 1000)
            ids = r.identifiers if hasattr(r, "identifiers") else r[0]
            if any(int(j) < N and int(ev[int(j)]) in gold[i] for j in ids):
                hits += 1
        lat = np.array(lat)
        out.append(dict(name="diskann-R%d-pq%d-L%d" % (a.degree, a.pq_bytes, L), N=int(N), nq=int(Q.shape[0]),
                        recall_at_k=hits / float(Q.shape[0]), hits=int(hits),
                        lat_ms_p50=float(np.percentile(lat, 50)), lat_ms_p95=float(np.percentile(lat, 95)),
                        lat_ms_p99=float(np.percentile(lat, 99)), files=files,
                        search_peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
        log("L=%d rec %.3f p50 %.2f p99 %.2f rss %.0fMB" % (L, out[-1]["recall_at_k"], out[-1]["lat_ms_p50"],
                                                            out[-1]["lat_ms_p99"], out[-1]["search_peak_rss_MB"]))
        json.dump(out, open(a.out, "w"), indent=1)
    print("DISKANN_SEARCH_DONE", flush=True)


if __name__ == "__main__":
    main()
