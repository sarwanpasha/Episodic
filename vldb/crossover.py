#!/usr/bin/env python3
"""Footprint against stream length, to test S(N) = S0 + N*b and N* = S0/b.

Builds each index over prefixes of the 9M stream and records the serialized
size only.  The closed forms being tested are written next to each family.
"""
import json, os, sys, time
import numpy as np

ROOT = "."
sys.path.insert(0, os.path.join(ROOT, "vldb"))
from sysbench import make, log  # noqa: E402
from sysbench2 import load_stream, set_threads  # noqa: E402
from sysbench4 import Fac  # noqa: E402

D = 768
FAM = [
    ("simhash-64", {"type": "simhash", "nbits": 64}, 4 * 64 * D, 8.0),
    ("simhash-256", {"type": "simhash", "nbits": 256}, 4 * 256 * D, 32.0),
    ("simhash-1024", {"type": "simhash", "nbits": 1024}, 4 * 1024 * D, 128.0),
    ("pq-32", {"type": "pq", "P": 32}, 1024 * D, 32.0),
    ("pq-64", {"type": "pq", "P": 64}, 1024 * D, 64.0),
    ("opq-32", {"name": "opq32", "family": "opq", "P": 32, "factory": "OPQ32,PQ32"}, 1024 * D + 4 * D * D, 32.0),
    ("ivfpq-64", {"type": "ivfpq", "P": 64, "nlist": 4096, "nprobe": 16}, 4 * 4096 * D + 1024 * D, 72.0),
]
LADDER = [10000, 30000, 100000, 300000, 1000000, 3000000]


def main():
    V, Q, ev, gold = load_stream(os.path.join(ROOT, "stream/s9m/meta.json"), LADDER[-1], 10)
    Vf = np.ascontiguousarray(np.asarray(V).astype(np.float32))
    wd = os.path.join(ROOT, "vldb/idx9m/crossover")
    os.makedirs(wd, exist_ok=True)
    out = []
    set_threads(32)
    for name, spec, S0, b in FAM:
        rows = []
        for n in LADDER:
            if name.startswith("ivfpq") and n < 300000:
                continue
            idx = Fac(spec, D) if "factory" in spec else make(spec, D)
            idx.build(Vf[:n])
            ser = idx.save(os.path.join(wd, "%s_%d" % (name, n)))
            rows.append(dict(N=n, serialized=int(ser)))
            log("  %-13s N=%8d ser=%12d  B/ev=%10.2f" % (name, n, ser, ser / n))
            del idx
        out.append(dict(family=name, S0_theory=S0, b_theory=b, Nstar_theory=S0 / b, rows=rows))
        json.dump(out, open(os.path.join(ROOT, "vldb/v2_crossover.json"), "w"), indent=1)
    print("CROSSOVER_DONE", flush=True)


if __name__ == "__main__":
    main()
