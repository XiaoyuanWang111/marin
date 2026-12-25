"""Frozen prompt embeddings for the prompt models: BAAI/bge-small-en-v1.5 at a pinned revision, one processor thread.

Usage: python -I embed_prompts.py OUT_NPZ HF_HOME PROMPT_PARQUET [PROMPT_PARQUET ...]
Embeds every distinct `task_prompt` text of the given tables (keyed by `text_key`, the first 16 hex digits of the
text's sha256), as normalised float32 vectors. Resumes from OUT_NPZ if it exists, so it can run while the build
streams and be run again on the final `prompts.parquet`.
"""

import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BATCH = 16
CHECKPOINT_EVERY = 256


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main() -> None:
    out, hf_home, *tables = sys.argv[1:]
    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(1)
    texts = pd.concat([pd.read_parquet(t, columns=["task_prompt"]) for t in tables]).task_prompt.fillna("")
    texts = pd.DataFrame({"text": texts.drop_duplicates()})
    texts["key"] = texts.text.map(text_key)
    texts = texts.drop_duplicates("key").sort_values("key").reset_index(drop=True)
    keys, embs = [], []
    if os.path.exists(out):
        z = np.load(out, allow_pickle=False)
        keys, embs = list(z["text_key"]), list(z["emb"])
    todo = texts[~texts.key.isin(set(keys))]
    print(f"{len(texts)} distinct prompt texts, {len(keys)} already embedded, {len(todo)} to do", flush=True)
    if len(todo) == 0:
        return
    model = SentenceTransformer(MODEL, device="cpu", revision=REVISION)
    t0 = time.time()
    for start in range(0, len(todo), CHECKPOINT_EVERY):
        chunk = todo.iloc[start:start + CHECKPOINT_EVERY]
        emb = model.encode(chunk.text.tolist(), batch_size=BATCH, normalize_embeddings=True)
        keys += chunk.key.tolist()
        embs += list(emb.astype(np.float32))
        tmp = out[: -len(".npz")] + ".tmp.npz"
        np.savez(tmp, text_key=np.array(keys), emb=np.stack(embs))
        os.replace(tmp, out)
        print(f"{len(keys)} embedded, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
