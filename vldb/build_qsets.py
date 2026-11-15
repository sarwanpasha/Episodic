#!/usr/bin/env python3
"""Further query sets over the 9M streams.

locomo: LoCoMo turns and questions under a chosen encoder, placed ahead of
the matching 9M stream.  msdev: the MS MARCO dev queries with their official
relevance labels, searched against the stream that already holds the 8.8M
passages, so the queries and the corpus share a domain.  No vectors are
copied for msdev; its metadata points at the existing file.
"""
import argparse, json, os, tarfile, urllib.request
import numpy as np

ROOT = "."
MS = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
ENC = {"mpnet": ("sentence-transformers/all-mpnet-base-v2", "mean", "", 384, "stream/s9m"),
       "bge": ("BAAI/bge-base-en-v1.5", "cls", "Represent this sentence for searching relevant passages: ", 512, "stream/s9m_bge")}


def log(*a):
    print("[qsets]", *a, flush=True)


def encode(texts, enc, is_query, batch=64):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name, pool, prefix, maxlen, _ = ENC[enc]
    cache = os.path.join(ROOT, "models")
    tok = AutoTokenizer.from_pretrained(name, cache_dir=cache)
    mod = AutoModel.from_pretrained(name, cache_dir=cache).eval()
    if is_query and prefix:
        texts = [prefix + t for t in texts]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
            h = mod(**b).last_hidden_state
            if pool == "cls":
                e = h[:, 0]
            else:
                m = b["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
            if (i // batch) % 25 == 0:
                log("encoded", i + len(texts[i:i + batch]), "/", len(texts))
    return np.concatenate(out).astype(np.float32)


def finish(out_dir, vec_path, N, D, ev, Q, gold, extra):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "ev_sess.npy"), ev)
    np.save(os.path.join(out_dir, "query_vectors.npy"), Q.astype(np.float16))
    np.save(os.path.join(out_dir, "q_gold_sess.npy"), np.array(gold, dtype=object), allow_pickle=True)
    m = {"N": int(N), "D": int(D), "dtype": "float16", "vectors": vec_path,
         "ev_sess": os.path.join(out_dir, "ev_sess.npy"),
         "query_vectors": os.path.join(out_dir, "query_vectors.npy"),
         "q_gold_sess": os.path.join(out_dir, "q_gold_sess.npy")}
    m.update(extra)
    json.dump(m, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    log("wrote", out_dir, "N", N, "queries", len(gold))


def do_locomo(enc):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "vldb"))
    from build_locomo9m import build
    texts, q_gold, questions = build(json.load(open(os.path.join(ROOT, "data/locomo10.json"))))
    V = encode(texts, enc, False)
    Q = encode(questions, enc, True)
    top = np.argsort(-(Q @ V.T), axis=1)[:, :10]
    hit = float(np.mean([len(set(top[i].tolist()) & set(q_gold[i].tolist())) > 0 for i in range(len(q_gold))]))
    log("exact recall@10 on LoCoMo alone", enc, round(hit, 4))
    src = json.load(open(os.path.join(ROOT, ENC[enc][4], "meta.json")))
    out_dir = os.path.join(ROOT, "stream/s9m_locomo_" + enc)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "vectors.f16")
    with open(out + ".tmp", "wb", buffering=8 << 20) as fo, open(src["vectors"], "rb") as fi:
        fo.write(V.astype(np.float16).tobytes())
        while True:
            buf = fi.read(256 << 20)
            if not buf:
                break
            fo.write(buf)
    os.replace(out + ".tmp", out)
    Nl, D = V.shape
    N = Nl + src["N"]
    assert os.path.getsize(out) == N * D * 2
    ev = np.full(N, -1, dtype=np.int32)
    ev[:Nl] = np.arange(Nl, dtype=np.int32)
    finish(out_dir, out, N, D, ev, Q, q_gold, {"n_locomo": int(Nl), "n_front": int(Nl), "encoder": enc, "alone_recall_at_10": hit})


def do_msdev(enc):
    d = os.path.join(ROOT, "data/msmarco_dev")
    os.makedirs(d, exist_ok=True)
    qt, qr = os.path.join(d, "queries.tar.gz"), os.path.join(d, "qrels.dev.small.tsv")
    if not os.path.exists(os.path.join(d, "queries.dev.tsv")):
        urllib.request.urlretrieve(MS + "queries.tar.gz", qt)
        with tarfile.open(qt) as t:
            t.extract("queries.dev.tsv", d)
    if not os.path.exists(qr):
        urllib.request.urlretrieve(MS + "qrels.dev.small.tsv", qr)
    qtext = {}
    for line in open(os.path.join(d, "queries.dev.tsv"), encoding="utf-8"):
        a, b = line.rstrip("\n").split("\t", 1)
        qtext[int(a)] = b
    rel = {}
    for line in open(qr):
        p = line.split()
        rel.setdefault(int(p[0]), set()).add(int(p[2]))
    qids = sorted(q for q in rel if q in qtext)
    rng = np.random.default_rng(0)
    qids = [qids[i] for i in rng.permutation(len(qids))]      # a prefix is then a random sample
    log("dev queries with labels", len(qids))
    src = json.load(open(os.path.join(ROOT, ENC[enc][4], "meta.json")))
    off = src["n_lme"]
    Q = encode([qtext[q] for q in qids], enc, True)
    gold = [np.array(sorted(off + p for p in rel[q]), dtype=np.int32) for q in qids]
    N, D = src["N"], src["D"]
    Vm = np.memmap(src["vectors"], dtype=np.float16, mode="r", shape=(N, D))
    g0 = np.stack([Vm[int(g[0])].astype(np.float32) for g in gold[:300]])
    r0 = np.stack([Vm[int(i)].astype(np.float32) for i in rng.integers(off, N, 300)])
    log("alignment check: mean cos(query, its labelled passage) %.3f  vs random passage %.3f"
        % (float(np.mean(np.sum(Q[:300] * g0, 1))), float(np.mean(np.sum(Q[:300] * r0, 1)))))
    ev = np.arange(N, dtype=np.int32)
    out_dir = os.path.join(ROOT, "stream/s9m_msdev_" + enc)
    finish(out_dir, src["vectors"], N, D, ev, Q, gold, {"n_front": 0, "encoder": enc, "labels": "qrels.dev.small"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["locomo", "msdev"])
    ap.add_argument("--enc", required=True, choices=["mpnet", "bge"])
    a = ap.parse_args()
    (do_locomo if a.what == "locomo" else do_msdev)(a.enc)
    print("QSETS_DONE", flush=True)
