#!/usr/bin/env python3
"""Crossover fit and a monthly cost model, from the saved measurements only.

Unit prices are derived from three us-east-1 on-demand Linux list prices read
on 14 Nov 2026: r8a.8xlarge (32 vCPU, 256 GiB) 2.55616 USD/h, m8a.8xlarge
(32 vCPU, 128 GiB) 1.94752 USD/h, r8id.8xlarge (r8a plus 1900 GiB NVMe)
2.66112 USD/h.  The r8a/m8a pair differs only in memory and the r8id/r8a pair
only in local disk, which separates the three unit prices.
"""
import json, os
import numpy as np

R = "./vldb/"
H = 730.0
RAM = (2.55616 - 1.94752) / 128.0 * H          # USD per GiB-month
CPU = (1.94752 - 128.0 * (2.55616 - 1.94752) / 128.0) / 32.0 * H   # USD per vCPU-month
NVME = (2.66112 - 2.55616) / 1900.0 * H        # USD per GiB-month
G = float(1 << 30)


def L(n):
    try:
        return json.load(open(R + n + ".json"))
    except Exception:
        return []


out = {"unit_prices": {"ram_usd_per_GiB_month": RAM, "vcpu_usd_per_month": CPU, "nvme_usd_per_GiB_month": NVME}}
print("UNIT PRICES  RAM %.3f $/GiB-mo   vCPU %.2f $/mo   NVMe %.4f $/GiB-mo" % (RAM, CPU, NVME))

# ---------------------------------------------------------------- crossover
nine = {}
for k, fam in (("sh64", "simhash-64"), ("sh256", "simhash-256"), ("sh1024", "simhash-1024"), ("pq32", "pq-32"), ("pq64", "pq-64"), ("ivf", "ivfpq-64")):
    r = L("v2_lat_%s_r1" % k)
    if r and "error" not in r[0]:
        nine[fam] = (r[0]["N"], r[0]["serialized_B_per_event"] * r[0]["N"])
r = L("v2_fac_opq")
if r:
    nine["opq-32"] = (r[0]["N"], r[0]["serialized_B_per_event"] * r[0]["N"])
cx = []
print("CROSSOVER  family        S0_fit/S0_theory   b_fit  b_theory   N*_fit   N*_theory   max|resid|   heldout_err@9M")
for f in L("v2_crossover"):
    N = np.array([x["N"] for x in f["rows"]], float)
    S = np.array([x["serialized"] for x in f["rows"]], float)
    b, S0 = np.polyfit(N, S, 1)
    res = float(np.max(np.abs(S0 + b * N - S) / S))
    k = max(2, len(N) // 2)
    b2, S02 = np.polyfit(N[:k], S[:k], 1)
    held = None
    if f["family"] in nine:
        n9, s9 = nine[f["family"]]
        held = float((S02 + b2 * n9 - s9) / s9)
    d = dict(family=f["family"], S0_fit=float(S0), b_fit=float(b), Nstar_fit=float(S0 / b), S0_theory=f["S0_theory"],
             b_theory=f["b_theory"], Nstar_theory=f["Nstar_theory"], max_rel_residual=res,
             heldout_fit_points=int(k), heldout_rel_err_9M=held)
    cx.append(d)
    print("  %-13s %8.4f        %8.3f %8.1f %10.0f %10.0f   %.2e   %s" % (d["family"], S0 / f["S0_theory"], b, f["b_theory"], S0 / b,
          f["Nstar_theory"], res, "n/a" if held is None else "%+.2e (fit on N<=%d)" % (held, int(N[k - 1]))))
out["crossover"] = cx

# --------------------------------------------------------------------- cost
rows = []


def add(name, res_B, disk_B, qps1, rec_lme, src):
    rows.append(dict(design=name, resident_B_per_event=res_B, disk_B_per_event=disk_B, qps_per_core=qps1, recall_lme_mpnet=rec_lme, source=src))


for k in ("exact", "sh64", "sh256", "sh1024", "pq32", "pq64", "ivf", "hnsw"):
    rs = [x for i in (1, 2, 3) for x in L("v2_lat_%s_r%d" % (k, i)) if "error" not in x]
    if rs:
        add(rs[0]["name"], rs[0]["serialized_B_per_event"], 0.0, float(np.mean([x["qps_1thread"] for x in rs])), rs[0]["recall_at_k"], "lat x3")
for n in ("v2_fac_opq", "v2_fac_sq"):
    for x in L(n):
        add(x["name"], x["serialized_B_per_event"], 0.0, x["qps_1thread"], x["recall_at_k"], n)
b = L("v2_dk_build")
for x in L("v2_dk_search"):
    if x["name"].endswith("L64") and b:
        add(x["name"], x["search_peak_rss_MB"] * 1048576.0 / x["N"], b["files"]["ann_disk.index"] / float(b["N"]), 1000.0 / x["lat_ms_p50"], x["recall_at_k"], "diskann, resident = search RSS")
for x in L("v2_ondisk_nvme"):
    if x["name"].endswith("np16"):
        add(x["name"], x["resident_B_per_event"], x["disk_B_per_event"], 1000.0 / x["lat_ms_p50"], x["recall_at_k"], "ondisk nvme")
for x in L("v2_disk_nvme"):
    if "error" not in x and x["name"].endswith("r100"):
        add(x["name"], x["predicted_B_per_event"], 3072.0, 1000.0 / x["lat_ms_p50"], x["recall_at_k"], "diskpq nvme")
N9 = 9088573.0
print("COST at N = 9.09M events, USD per month (memory + local disk + compute at the stated sustained query rate)")
print("  %-30s %9s %9s %9s %8s %8s | %9s %9s %9s | %s" % ("design", "res B/ev", "disk B/ev", "qps/core", "mem $", "disk $", "tot@1qps", "tot@100", "tot@1000", "recall"))
for r in rows:
    mem = r["resident_B_per_event"] * N9 / G * RAM
    dsk = r["disk_B_per_event"] * N9 / G * NVME
    r["mem_usd_month"], r["disk_usd_month"] = mem, dsk
    r["usd_per_million_events_month"] = (r["resident_B_per_event"] * RAM + r["disk_B_per_event"] * NVME) * 1e6 / G
    for q in (1, 100, 1000):
        r["total_usd_month_at_%dqps" % q] = mem + dsk + q / r["qps_per_core"] * CPU
    print("  %-30s %9.1f %9.1f %9.1f %8.2f %8.2f | %9.2f %9.2f %9.2f | %.3f" % (r["design"], r["resident_B_per_event"], r["disk_B_per_event"], r["qps_per_core"], mem, dsk,
          r["total_usd_month_at_1qps"], r["total_usd_month_at_100qps"], r["total_usd_month_at_1000qps"], r["recall_lme_mpnet"]))
out["cost_9M"] = rows
json.dump(out, open(R + "v2_analysis.json", "w"), indent=1)
print("ANALYSIS_DONE")
