"""Prefix value models, planted-signal control: the harness must find a signal from the position where it starts, not before.

Synthetic single-answer records: groups of 8 attempts with random labels (each group mixed), lengths drawn the same
way for both labels, words drawn from one vocabulary. From model token P0 on, passing attempts also carry a marker
word and extra doubt words; before P0 the two labels are drawn identically. The real cut (with the real tokenizer),
the real K1 and K2 features and the real fitting code are used; models are fitted on 4 of 5 task folds and tested on
the fifth, at fixed prefix lengths below and above P0.

Usage: python -I p2_synthetic.py TOKENIZER_JSON OUT_CSV [MODEL_DIR]   (with MODEL_DIR: K3 only, on a smaller set)
"""

import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2_fit as F  # noqa: E402
import p2lib as L  # noqa: E402
from p2_embed import embedder  # noqa: E402

P0 = 400
TEST_L = (100, 200, 300, 380, 450, 550, 700)
VOCAB = ("the a of to and is in that we so let x y z equal sum then number value case first second next check "
         "compute gives root square term both side total each find solve".split())
DOUBT = ("wait", "hmm", "actually")


def make_records(tok, n_tasks: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    recs = []
    for t in range(n_tasks):
        while True:
            y = rng.integers(0, 2, 8)
            if 0 < y.sum() < 8:
                break
        for i in range(8):
            n_words = int(rng.integers(900, 1800))
            words = list(rng.choice(VOCAB, n_words))
            for j in range(n_words):
                if rng.random() < 0.02:
                    words[j] = str(rng.choice(DOUBT))
            text = " ".join(words)
            if y[i] == 1:
                # rewrite everything after model token P0 (the reasoning's lead token counts as one)
                enc = tok.encode(text, add_special_tokens=False)
                cut = enc.offsets[P0 - 2][1]
                cut = text.index(" ", cut) if " " in text[cut:] else len(text)
                rest = text[cut:].split()
                for j in range(len(rest)):
                    u = rng.random()
                    if u < 0.08:
                        rest[j] = "zebra"
                    elif u < 0.12:
                        rest[j] = "wait"
                text = text[:cut] + " " + " ".join(rest)
            n = len(tok.encode(text, add_special_tokens=False).ids) + 1
            seg = dict(role="assistant", kind="reasoning", text=text, n_tokens=n, turn=0, source="sampled",
                       orig_chars=len(text))
            recs.append(dict(rollout_id=f"t{t}r{i}", task_id=f"t{t}", group_id=f"g{t}", family="polaris-53k",
                             y=int(y[i]), n_model_tokens=n, segments=[seg]))
    return recs


def main() -> None:
    tok = Tokenizer.from_file(sys.argv[1])
    out_csv = sys.argv[2]
    model_dir = sys.argv[3] if len(sys.argv) > 3 else None

    def enc(text):
        return np.array([o[1] for o in tok.encode(text, add_special_tokens=False).offsets], dtype=np.int64)

    rows = []
    for name, n_tasks in ((("K3", 40),) if model_dir else (("K1+K2", 250),)):
        recs = make_records(tok, n_tasks, 0 if name == "K1+K2" else 1)
        preps = {r["rollout_id"]: L.prepare(r) for r in recs}
        meta = pd.DataFrame([{k: r[k] for k in ("rollout_id", "task_id", "group_id", "family", "y",
                                                "n_model_tokens")} for r in recs])
        meta["fold"] = meta.task_id.str[1:].astype(int) % 5
        rng = np.random.default_rng(2)
        cut_list = []

        def cut_id(rid, Lc):
            cut_list.append((rid, int(Lc)))
            return len(cut_list) - 1

        pw = []
        for gid, g in meta.groupby("group_id"):
            for a in g.itertuples():
                others = g[g.y != a.y]
                b = others.iloc[int(rng.integers(len(others)))]
                f = float(rng.choice(L.FRACTIONS))
                Lc = int(np.floor(f * min(a.n_model_tokens, b.n_model_tokens)))
                pw.append(dict(rollout_id=a.rollout_id, task_id=a.task_id, group_id=gid, family=a.family,
                               fold=a.fold, y=a.y, g_logit=0.0, L=Lc, cut_id=cut_id(a.rollout_id, Lc)))
        pw = pd.DataFrame(pw)
        prs = []
        for gid, g in meta.groupby("group_id"):
            for a in g[g.y == 1].itertuples():
                for b in g[g.y == 0].itertuples():
                    rec = dict(task_id=a.task_id, fold=a.fold, group_id=gid)
                    for Lc in TEST_L:
                        rec[f"cp_{Lc}"] = cut_id(a.rollout_id, Lc)
                        rec[f"cf_{Lc}"] = cut_id(b.rollout_id, Lc)
                    f = float(rng.choice(L.FRACTIONS))
                    Lt = int(np.floor(f * min(a.n_model_tokens, b.n_model_tokens)))
                    rec["cp"] = cut_id(a.rollout_id, Lt)
                    rec["cf"] = cut_id(b.rollout_id, Lt)
                    prs.append(rec)
        prs = pd.DataFrame(prs)
        if name == "K1+K2":
            dfa = np.zeros(1 << L.HASH_BITS, np.int64)
            dfb = np.zeros(1 << L.HASH_BITS, np.int64)
            for p in preps.values():
                a, b = L.k2_full_buckets(p)
                dfa[a] += 1
                dfb[b] += 1
            vocab = L.k2_vocab(dfa, dfb, int(0.005 * len(preps)))
            k1 = np.zeros((len(cut_list), len(L.K1_NAMES)), np.float32)
            k2_rows = [None] * len(cut_list)
            by_r = {}
            for i, (rid, Lc) in enumerate(cut_list):
                by_r.setdefault(rid, []).append((i, Lc))
            for rid, items in by_r.items():
                p = preps[rid]
                c1 = L.k1_context(p, [])
                c2 = L.k2_context(p, vocab)
                cts = [L.cut(p, Lc, enc) for _, Lc in items]
                x2 = L.k2_features(c2, vocab, [c.p_cut for c in cts])
                for j, ((i, _), ct) in enumerate(zip(items, cts)):
                    k1[i] = L.k1_features(p, c1, ct)
                    k2_rows[i] = x2[j]
            feats = {"K1": F.Dense(k1, np.arange(len(cut_list))),
                     "K2": _sparse_feat(sp.vstack(k2_rows, format="csr"))}
        else:
            emb = embedder(model_dir, 1)
            texts = []
            for rid, Lc in cut_list:
                p = preps[rid]
                texts.append(L.k3_text(p, L.cut(p, Lc, enc)))
            e = np.concatenate([emb(texts[i: i + 16]) for i in range(0, len(texts), 16)])
            feats = {"K3": F.Dense(e.astype(np.float32), np.arange(len(cut_list)))}
        for kname, feat in feats.items():
            for form in F.FORMS:
                acc = {Lc: [] for Lc in TEST_L}
                for k in range(5):
                    tr_pw, tr_pr = pw[pw.fold != k], prs[prs.fold != k]
                    te = prs[prs.fold == k]
                    sc = None if feat.sparse else feat.scaler(tr_pw.cut_id.values)
                    w = F.fit_form(feat, form, 1.0 if kname != "K2" else 3.0, tr_pw, tr_pr, ["polaris-53k"], sc, 0)
                    for Lc in TEST_L:
                        a = F.score(feat, te[f"cp_{Lc}"].values, w, sc)
                        b = F.score(feat, te[f"cf_{Lc}"].values, w, sc)
                        acc[Lc].append(L.pair_correct(a, b))
                for Lc in TEST_L:
                    v = np.concatenate(acc[Lc])
                    tasks = np.concatenate([prs[prs.fold == k].task_id.values for k in range(5)])
                    m, lo, hi = L.boot_mean(v, tasks, 2000, 0)
                    rows.append(dict(model=kname, form=form, L=Lc, planted_from=P0, n_pairs=len(v), acc=m, lo=lo,
                                     hi=hi, contains_half=lo <= 0.5 <= hi, above_chance=lo > 0.5))
                    print(kname, form, Lc, round(m, 3), round(lo, 3), round(hi, 3), flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def _sparse_feat(m: sp.csr_matrix):
    class S:
        sparse = True

        def has(self, ids):
            return np.ones(len(ids), bool)

        def scaler(self, ids):
            return None

        def z(self, ids, sc):
            return m[ids]

    return S()


if __name__ == "__main__":
    main()
