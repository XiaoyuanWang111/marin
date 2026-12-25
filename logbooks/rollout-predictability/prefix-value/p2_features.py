"""Prefix value models, stage 2: K1 and K2 features and K3 input texts at every planned cut.

Usage: python -I p2_features.py BUILD_DIR OUT_DIR TOKENIZER_JSON WORKER N_WORKERS
Each worker takes every N-th build part (sorted) and writes OUT_DIR/feat/<part>.npz (+ k3 texts, answers).
"""

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2lib as L  # noqa: E402


def main() -> None:
    build_dir, out_dir, tok_path, worker, n_workers = sys.argv[1:6]
    worker, n_workers = int(worker), int(n_workers)
    tok = Tokenizer.from_file(tok_path)

    def enc(text: str) -> np.ndarray:
        if not text:
            return np.zeros(0, np.int64)
        return np.array([o[1] for o in tok.encode(text, add_special_tokens=False).offsets], dtype=np.int64)

    cuts = pd.read_parquet(os.path.join(out_dir, "cuts.parquet"))
    k3_ids = set(pd.read_parquet(os.path.join(out_dir, "k3_cut_ids.parquet")).cut_id) if os.path.exists(
        os.path.join(out_dir, "k3_cut_ids.parquet")) else set()
    v = np.load(os.path.join(out_dir, "k2_vocab.npz"))
    vocab = L.K2Vocab(v["map_a"], v["map_b"])
    prompts = pd.concat([pd.read_parquet(f, columns=["prompt_hash", "task_prompt"])
                         for f in glob.glob(os.path.join(build_dir, "prompt_parts", "*.parquet"))])
    prompts = prompts.drop_duplicates("prompt_hash").set_index("prompt_hash").task_prompt.to_dict()
    feat_dir = os.path.join(out_dir, "feat")
    os.makedirs(feat_dir, exist_ok=True)
    parts = sorted(cuts.part.unique())[worker::n_workers]
    for part in parts:
        dest = os.path.join(feat_dir, part.removesuffix(".parquet") + ".npz")
        if os.path.exists(dest):
            continue
        t0 = time.time()
        c = cuts[cuts.part == part]
        by_row = {r: x for r, x in c.groupby("row")}
        pf = pq.ParquetFile(os.path.join(build_dir, "rollouts", part))
        ids, k1s, k2s, states, k3 = [], [], [], [], []
        answers = []
        base = 0
        for rg in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            rows = [r for r in range(base, base + n) if r in by_row]
            if rows:
                t = pf.read_row_group(rg, columns=["rollout_id", "family", "prompt_hash", "segments"]).to_pylist()
                for r in rows:
                    rec = t[r - base]
                    x = by_row[r]
                    assert (x.rollout_id == rec["rollout_id"]).all()
                    prep = L.prepare(rec)
                    paths = [] if rec["family"] in L.SINGLE_ANSWER else L.prompt_paths(prompts.get(rec["prompt_hash"], ""))
                    c1 = L.k1_context(prep, paths)
                    c2 = L.k2_context(prep, vocab)
                    cts = [L.cut(prep, int(Lc), enc) for Lc in x.L]
                    ids.append(x.cut_id.values)
                    k1s.append(np.stack([L.k1_features(prep, c1, ct) for ct in cts]).astype(np.float32))
                    k2s.append(L.k2_features(c2, vocab, [ct.p_cut for ct in cts]))
                    states.append(np.array([L.states_answer(prep, ct) for ct in cts]))
                    for cid, ct in zip(x.cut_id.values, cts):
                        if cid in k3_ids:
                            k3.append((int(cid), L.k3_text(prep, ct)))
                    if rec["family"] in L.SINGLE_ANSWER:
                        a = L.extract_answer(prep.segs)
                        answers.append(dict(rollout_id=rec["rollout_id"], answer=a,
                                            norm=None if a is None else L.normalize_answer(a)))
            base += n
        k2 = sp.vstack(k2s, format="csr") if k2s else sp.csr_matrix((0, vocab.dim), dtype=np.float32)
        np.savez(dest + ".tmp.npz", cut_id=np.concatenate(ids), k1=np.concatenate(k1s), k2_data=k2.data.astype(np.float32),
                 k2_indices=k2.indices.astype(np.int32), k2_indptr=k2.indptr.astype(np.int64),
                 k2_shape=np.array(k2.shape), states=np.concatenate(states))
        if k3:
            pd.DataFrame(k3, columns=["cut_id", "text"]).to_parquet(dest.replace(".npz", ".k3.parquet"), index=False)
        if answers:
            pd.DataFrame(answers).to_parquet(dest.replace(".npz", ".answers.parquet"), index=False)
        os.replace(dest + ".tmp.npz", dest)
        print(time.strftime("%H:%M:%S", time.gmtime()), part, len(c), "cuts", round(time.time() - t0, 1), "s",
              flush=True)


if __name__ == "__main__":
    main()
