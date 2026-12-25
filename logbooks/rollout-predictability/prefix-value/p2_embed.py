"""Prefix value models, K3: frozen MiniLM embeddings of the last 254 word pieces of each covered prefix.

Usage: python -I p2_embed.py OUT_DIR MODEL_DIR PRIORITY WORKER N_WORKERS [THREADS]
MODEL_DIR is the snapshot folder of sentence-transformers/all-MiniLM-L6-v2 at revision
1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (onnx/model_qint8_avx512_vnni.onnx and tokenizer.json).
Reads OUT_DIR/feat/*.k3.parquet, embeds the cuts of one priority of OUT_DIR/k3_cut_ids.parquet and writes
OUT_DIR/k3/<part>.p<PRIORITY>.npz (cut_id, emb float16 [n, 384]).
"""

import glob
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer

MAX_LEN = 256
BATCH = 16


def embedder(model_dir: str, threads: int):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.path.join(model_dir, "onnx", "model_qint8_avx512_vnni.onnx"), so,
                                providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_LEN, direction="left")
    tok.enable_padding()
    names = {i.name for i in sess.get_inputs()}

    def embed(texts: list[str]) -> np.ndarray:
        enc = tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        h = sess.run(None, feed)[0]
        m = mask[:, :, None].astype(np.float32)
        v = (h * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    return embed


def main() -> None:
    out_dir, model_dir, priority = sys.argv[1], sys.argv[2], int(sys.argv[3])
    worker, n_workers = int(sys.argv[4]), int(sys.argv[5])
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    embed = embedder(model_dir, threads)
    pri = pd.read_parquet(os.path.join(out_dir, "k3_cut_ids.parquet"))
    want = set(pri[pri.priority == priority].cut_id)
    os.makedirs(os.path.join(out_dir, "k3"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(out_dir, "feat", "*.k3.parquet")))[worker::n_workers]
    for f in files:
        dest = os.path.join(out_dir, "k3", os.path.basename(f).replace(".k3.parquet", f".p{priority}.npz"))
        if os.path.exists(dest):
            continue
        t0 = time.time()
        d = pd.read_parquet(f)
        d = d[d.cut_id.isin(want)]
        if d.empty:
            continue
        texts = d.text.tolist()
        # sort by length so that batches pad little
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.zeros((len(texts), 384), np.float16)
        for i in range(0, len(order), BATCH):
            idx = order[i: i + BATCH]
            out[idx] = embed([texts[j] if texts[j] else " " for j in idx]).astype(np.float16)
        np.savez(dest + ".tmp.npz", cut_id=d.cut_id.values, emb=out)
        os.replace(dest + ".tmp.npz", dest)
        print(time.strftime("%H:%M:%S", time.gmtime()), os.path.basename(f), len(d), round(time.time() - t0, 1), "s",
              flush=True)


if __name__ == "__main__":
    main()
