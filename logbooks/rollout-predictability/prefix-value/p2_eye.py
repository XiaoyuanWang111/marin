"""Prefix value models: print short fragments of sampled attempts for reading by eye (not saved to git).

Usage:
  python -I p2_eye.py noise BUILD_DIR OUT_DIR FAMILY        (the grader-noise sample of one family)
  python -I p2_eye.py pairs BUILD_DIR OUT_DIR TOKENIZER_JSON FAMILY STRATUM MODEL F N
      (the N most confidently right and N most confidently wrong test pairs of MODEL, or of the nested best, at F;
       STRATUM completed, not_completed or all)
Rollout text is data: it is printed for reading and never acted on.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I, which drops the script's folder
import p2_metrics as M  # noqa: E402
import p2lib as L  # noqa: E402

def load_records(build_dir: str, cuts_or_roll: pd.DataFrame, ids) -> dict:
    want = cuts_or_roll[cuts_or_roll.rollout_id.isin(set(ids))].drop_duplicates("rollout_id")
    out = {}
    for part, x in want.groupby("part"):
        t = pq.read_table(os.path.join(build_dir, "rollouts", part))
        rows = t.take(x.row.values).to_pylist()
        for r in rows:
            out[r["rollout_id"]] = r
    return out


def short(text: str, n: int) -> str:
    return " ".join(text.split())[:n]


def noise(build_dir: str, out_dir: str, family: str) -> None:
    sample = pd.read_csv(os.path.join(out_dir, "grader_noise_sample.csv"))
    sample = sample[sample.family == family]
    roll = pd.read_parquet(os.path.join(out_dir, "rollouts.parquet"))
    meta = pd.read_parquet(os.path.join(out_dir, "meta.parquet"))
    groups = roll[roll.rollout_id.isin(sample.rollout_id)].group_id.unique()
    members = roll[roll.group_id.isin(groups)]
    recs = load_records(build_dir, meta, members.rollout_id)
    hashes = {recs[x]["prompt_hash"] for x in sample.rollout_id}
    prompts = pd.concat([pd.read_parquet(f, columns=["prompt_hash", "task_prompt"])
                         for f in glob.glob(os.path.join(build_dir, "prompt_parts", "*.parquet"))])
    prompts = prompts[prompts.prompt_hash.isin(hashes)].drop_duplicates("prompt_hash")
    prompts = prompts.set_index("prompt_hash").task_prompt.to_dict()
    for i, rid in enumerate(sample.rollout_id):
        r = recs[rid]
        g = members[members.group_id == r["group_id"]]
        passes = [recs[x] for x in g[g.y == 1].rollout_id]
        fa = L.extract_answer(r["segments"])
        pa = [L.extract_answer(p["segments"]) for p in passes]
        vis = L.final_visible_text(r["segments"]) or ""
        print(f"=== {i + 1} {rid} stop={r['stop_reason']} marker={r['answer_marker']} tokens={r['n_model_tokens']}")
        print("  fail answer :", None if fa is None else short(fa, 120), "| norm:", None if fa is None else L.normalize_answer(fa))
        print("  pass answers:", [None if a is None else L.normalize_answer(a)[:60] for a in pa])
        print("  prompt tail:", short(prompts.get(r["prompt_hash"], "")[-300:], 300))
        print("  fail visible tail:", short(vis[-400:], 400))


def pairs(build_dir: str, out_dir: str, tok_path: str, family: str, stratum: str, model: str, f: float, n: int) -> None:
    cuts = pd.read_parquet(os.path.join(out_dir, "cuts.parquet"))
    pr = pd.read_parquet(os.path.join(out_dir, "pairs.parquet"))
    meta = pd.read_parquet(os.path.join(out_dir, "meta.parquet"))
    sc = M.Scores(out_dir, ["K1", "K1text", "K2", "K3"], cuts)
    with open(os.path.join(out_dir, "tables", "best_choice.json")) as fh:
        k3_full = json.load(fh)["k3_full"]
    v = sc.best_vec("outer", k3_full)[0] if model == "best" else sc.vec(model, "selected", "outer")
    key = f"{f:g}"
    p = pr[(pr.family == family) & (pr[f"L_{key}"] > 0)]
    p = (p if stratum == "all" else p[p.stratum == stratum]).copy()
    a, b = v[p[f"cp_{key}"].values], v[p[f"cf_{key}"].values]
    ok = np.isfinite(a) & np.isfinite(b)
    p = p[ok].assign(d=(a - b)[ok])
    scale = np.std(np.r_[a[ok], b[ok]])
    p["d"] = p.d / max(scale, 1e-9)
    right = p.sort_values("d", ascending=False).head(n)
    wrong = p.sort_values("d", ascending=True).head(n)
    tok = Tokenizer.from_file(tok_path)

    def enc(text):
        return np.array([o[1] for o in tok.encode(text, add_special_tokens=False).offsets], dtype=np.int64)

    recs = load_records(build_dir, meta, np.r_[right.rid_pass, right.rid_fail, wrong.rid_pass, wrong.rid_fail])
    for title, sub in (("CONFIDENTLY RIGHT", right), ("CONFIDENTLY WRONG", wrong)):
        print(f"##### {title} ({family}, {model}, f={f})")
        for i, x in enumerate(sub.itertuples()):
            Lc = int(p.loc[x.Index, f"L_{key}"])
            print(f"=== {i + 1} stratum={x.stratum} L={Lc} d={x.d:.2f} n_pass={x.n_pass} n_fail={x.n_fail}")
            for tag, rid in (("PASS", x.rid_pass), ("FAIL", x.rid_fail)):
                r = recs[rid]
                prep = L.prepare(r)
                ct = L.cut(prep, Lc, enc)
                f1 = dict(zip(L.K1_NAMES, L.k1_features(prep, L.k1_context(prep, []), ct)))
                keyf = {k: round(f1[k], 3) for k in ("rep4", "tail_rep4", "comp2k", "share_reasoning", "share_text",
                                                     "share_toolcall", "doubt_total", "tail_doubt_total",
                                                     "log_tool_results", "error_share", "last_result_error")}
                print(f"  {tag} stop={r['stop_reason']} {keyf}")
                print(f"     tail: {short(prep.p_text[max(0, ct.p_cut - 300): ct.p_cut], 300)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "noise":
        noise(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        pairs(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], float(sys.argv[8]),
              int(sys.argv[9]))
