#!/usr/bin/env python3
"""A second query set at scale: LoCoMo turns placed ahead of the 9M stream.

LoCoMo is public, so it is rebuilt here from the released file with the same
encoder and the same turn-level gold as before.  Its 5,882 turns go to the
front and every event of the existing stream becomes a distractor, which
gives 1,977 questions against about 9.09M events.
"""
import json, os, sys, urllib.request
import numpy as np

ROOT = "."
URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
SRC = os.path.join(ROOT, "stream/s9m/meta.json")
OUT = os.path.join(ROOT, "stream/s9m_locomo")


def log(*a):
    print("[locomo9m]", *a, flush=True)


def build(data):
    texts, q_gold, questions = [], [], []
    for item in data:
        conv = item["conversation"]
        skeys = sorted([k for k in conv if k.startswith("session_") and not k.endswith("date_time")],
                       key=lambda s: int(s.split("_")[1]))
        dia = {}
        for sk in skeys:
            for t in conv[sk]:
                txt = (t.get("text") or "").strip()
                if not txt:
                    continue
                dia[t.get("dia_id")] = len(texts)
                texts.append("%s: %s" % (t.get("speaker", ""), txt))
        for q in item.get("qa", []):
            gold = [dia[e] for e in (q.get("evidence") or []) if e in dia]
            if not gold:
                continue
            q_gold.append(np.array(sorted(set(gold)), dtype=np.int32))
            questions.append(str(q.get("question", "")))
    return texts, q_gold, questions


def encode(texts, batch=64):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/all-mpnet-base-v2"
    cache = os.path.join(ROOT, "models")
    tok = AutoTokenizer.from_pretrained(name, cache_dir=cache)
    mod = AutoModel.from_pretrained(name, cache_dir=cache).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=384, return_tensors="pt")
            h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
            if (i // batch) % 20 == 0:
                log("encoded", i + len(texts[i:i + batch]), "/", len(texts))
    return np.concatenate(out).astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    raw = os.path.join(ROOT, "data/locomo10.json")
    if not os.path.exists(raw):
        urllib.request.urlretrieve(URL, raw)
    texts, q_gold, questions = build(json.load(open(raw)))
    log(len(texts), "turns", len(questions), "questions")
    V = encode(texts)
    Q = encode(questions)
    Nl, D = V.shape
    # sanity: exact recall@10 on LoCoMo alone
    S = Q @ V.T
    top = np.argsort(-S, axis=1)[:, :10]
    hit = np.mean([len(set(top[i].tolist()) & set(q_gold[i].tolist())) > 0 for i in range(len(q_gold))])
    log("exact recall@10 on LoCoMo alone", round(float(hit), 4))
    m = json.load(open(SRC))
    assert m["D"] == D
    out = os.path.join(OUT, "vectors.f16")
    with open(out + ".tmp", "wb", buffering=8 << 20) as fo, open(m["vectors"], "rb") as fi:
        fo.write(V.astype(np.float16).tobytes())
        while True:
            buf = fi.read(256 << 20)
            if not buf:
                break
            fo.write(buf)
    os.replace(out + ".tmp", out)
    N = Nl + m["N"]
    assert os.path.getsize(out) == N * D * 2
    ev = np.full(N, -1, dtype=np.int32)
    ev[:Nl] = np.arange(Nl, dtype=np.int32)
    np.save(os.path.join(OUT, "ev_sess.npy"), ev)
    np.save(os.path.join(OUT, "query_vectors.npy"), Q.astype(np.float16))
    np.save(os.path.join(OUT, "q_gold_sess.npy"), np.array(q_gold, dtype=object), allow_pickle=True)
    json.dump({"N": int(N), "D": int(D), "n_locomo": int(Nl), "dtype": "float16", "vectors": out,
               "ev_sess": os.path.join(OUT, "ev_sess.npy"),
               "query_vectors": os.path.join(OUT, "query_vectors.npy"),
               "q_gold_sess": os.path.join(OUT, "q_gold_sess.npy"),
               "locomo_alone_recall_at_10": float(hit)},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    log("done N =", N)
    print("LOCOMO9M_DONE", flush=True)


if __name__ == "__main__":
    main()
