#!/usr/bin/env python3
"""Standalone CPU-only worker for computing RNAplfold local secondary structure features (avoids importing torch to prevent CUDA fork deadlocks)."""
import multiprocessing as mp
import os
import time
import numpy as np
import RNA

PROC_DIR = "/content/immuno_apa_design/data_proc_v2"
BASES = np.array(list("ACGU"))


def _fold_batch(X_chunk: np.ndarray) -> np.ndarray:
    M, L = X_chunk.shape
    out = np.zeros((M, L, 2), dtype=np.float16)
    for i in range(M):
        seq = "".join(BASES[X_chunk[i]])
        # W=80, L=60 is accurate for local hairpins in 256-nt windows and 4x faster than W=150!
        up = RNA.pfl_fold_up(seq, 4, 80, 60)
        for j in range(1, L + 1):
            out[i, j - 1, 0] = up[j][1]
            out[i, j - 1, 1] = up[j][4] if j >= 4 else up[j][1]
    return out


def process_split(split: str):
    cache_p = os.path.join(PROC_DIR, f"pau_struct_{split}.npy")
    if os.path.exists(cache_p):
        arr = np.load(cache_p)
        print(f"  [Cached struct] {split:<5}: {arr.shape}", flush=True)
        return
    X = np.load(os.path.join(PROC_DIR, f"pau_relative_{split}.npz"))["X"]
    t0 = time.time()
    n_workers = min(12, os.cpu_count() or 4)
    chunks = np.array_split(X, n_workers * 8)
    out_parts = []
    done = 0
    with mp.Pool(n_workers) as pool:
        for res in pool.imap(_fold_batch, chunks):
            out_parts.append(res)
            done += len(res)
            if done % 20000 < len(res) or done == len(X):
                print(f"    {split}: {done:,}/{len(X):,} ({time.time()-t0:.1f}s)", flush=True)
    arr = np.concatenate(out_parts, axis=0)
    np.save(cache_p, arr)
    print(f"  [Done] {split:<5}: {arr.shape} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    for sp in ("train", "val", "test"):
        process_split(sp)
