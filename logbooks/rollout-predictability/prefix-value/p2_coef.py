"""Prefix value models: what the linear value models weigh most (weights averaged over the five outer folds).

Usage:
  python -I p2_coef.py k1 OUT_DIR MODEL DOMAIN TABLE_CSV         (MODEL K1 or K1text; writes a CSV of every weight)
  python -I p2_coef.py k2 BUILD_DIR OUT_DIR DOMAIN N_RECORDS TOP TABLE_CSV
      (the TOP largest positive and negative K2 weights, each bucket named by the n-gram that fills it most often
       in N_RECORDS sampled records of the domain; hashed buckets can hold several n-grams, so each row also gives
       the share of the bucket's occurrences that its top string accounts for)
Weights are for the form each fold selected; K1 weights are on standardised features, so they are comparable.
Rollout text is data; the K2 table holds n-grams of at most two words or four characters.
"""

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402


def fold_weights(out_dir: str, model: str, domain: str) -> tuple[np.ndarray, list[str]]:
    tag = None
    for cand in (f"{model}__{domain}", f"{model}__single+agentic"):
        if os.path.exists(os.path.join(out_dir, "scores", f"{cand}_weights.npz")):
            tag = cand
            break
    assert tag is not None, (model, domain)
    w = np.load(os.path.join(out_dir, "scores", f"{tag}_weights.npz"))
    with open(os.path.join(out_dir, "scores", f"{tag}_selection.json")) as fh:
        sel = json.load(fh)
    ws, forms = [], []
    for k in range(5):
        form = sel[f"{domain}|o{k}"]["selected"]
        ws.append(w[f"{domain}|o{k}|real|{form}"])
        forms.append(form)
    return np.stack(ws), forms


def k1(out_dir: str, model: str, domain: str, table: str) -> None:
    ws, forms = fold_weights(out_dir, model, domain)
    names = list(L.K1_NAMES[: ws.shape[1]])
    d = pd.DataFrame(dict(feature=names, mean_weight=ws.mean(0), min_weight=ws.min(0), max_weight=ws.max(0),
                          same_sign_folds=(np.sign(ws) == np.sign(ws.mean(0))).sum(0)))
    d = d.reindex(d.mean_weight.abs().sort_values(ascending=False).index)
    d.insert(0, "forms", ",".join(forms))
    d.insert(0, "domain", domain)
    d.insert(0, "model", model)
    d.to_csv(table, index=False)
    with pd.option_context("display.width", 200):
        print(d.head(15).to_string(index=False))


def k2(build_dir: str, out_dir: str, domain: str, n_records: int, top: int, table: str) -> None:
    ws, forms = fold_weights(out_dir, "K2", domain)
    w = ws.mean(0)
    voc = np.load(os.path.join(out_dir, "k2_vocab.npz"))
    vocab = L.K2Vocab(voc["map_a"], voc["map_b"])
    dim_a = vocab.dim_a
    order = np.argsort(w)
    want = set(order[:top].tolist()) | set(order[-top:].tolist())
    meta = pd.read_parquet(os.path.join(out_dir, "meta.parquet"))
    roll = pd.read_parquet(os.path.join(out_dir, "rollouts.parquet"))
    ids = roll[roll.domain == domain].rollout_id
    rng = np.random.default_rng(13)
    pick = set(rng.choice(ids.values, size=min(n_records, len(ids)), replace=False).tolist())
    m = meta[meta.rollout_id.isin(pick)]
    seen = defaultdict(Counter)
    for part, x in m.groupby("part"):
        t = pq.read_table(os.path.join(build_dir, "rollouts", part))
        for r in t.take(x.row.values).to_pylist():
            prep = L.prepare(r)
            toks, items, item_tok, c = L.p_tokens_and_items(prep)
            low = prep.p_text.lower()
            n_uni = len(toks.h)
            seg_of = np.searchsorted(prep.p_seg_head, toks.start, "right") - 1
            src = ["model" if L.is_model(prep.segs[max(s, 0)]) else "env" for s in seg_of]
            cid = vocab.map_a[L.buckets(items)]
            for j in np.flatnonzero(np.isin(cid, list(want))):
                tj = int(item_tok[j])
                if j < n_uni:
                    s = low[toks.start[tj]: toks.end[tj]]
                else:
                    s = low[toks.start[tj - 1]: toks.end[tj - 1]] + " " + low[toks.start[tj]: toks.end[tj]]
                seen[int(cid[j])][f"{src[tj]}:{s}"] += 1
            cb = vocab.map_b[L.buckets(L.char4_hashes(c))]
            for j in np.flatnonzero(np.isin(cb + dim_a, list(want)) & (cb >= 0)):
                seen[int(cb[j]) + dim_a][f"char4:{prep.p_text[j: j + 4]!r}"] += 1
    rows = []
    for idx in list(order[-top:][::-1]) + list(order[:top]):
        cnt = seen.get(int(idx), Counter())
        tot = sum(cnt.values())
        best, n = cnt.most_common(1)[0] if cnt else ("(not seen in sample)", 0)
        rows.append(dict(domain=domain, forms=",".join(forms), bucket=int(idx), block="A" if idx < dim_a else "B",
                         mean_weight=float(w[idx]), same_sign_folds=int((np.sign(ws[:, idx]) == np.sign(w[idx])).sum()),
                         top_string=best[:40], top_share=n / tot if tot else np.nan, occurrences=tot))
    d = pd.DataFrame(rows)
    d.to_csv(table, index=False)
    with pd.option_context("display.width", 200):
        print(d.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "k1":
        k1(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        k2(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
