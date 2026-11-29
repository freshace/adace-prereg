# -*- coding: utf-8 -*-
"""Verify pool alignment by the dedup mask (not by true cardinality).

The pool is `keep_mask(ds)` applied to the 50,000-row finetune file, truncated to
train_size. The recomputed estimates were produced for every row of that file, so the
correct mapping is `pool row k <-> file row where(mask)[k]`. This script checks that
mapping row by row and confirms which rows the mask removed.
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, BASE_DIR)

from universal.adace.scripts.dedup_mask import keep_mask  # noqa: E402

CACHE = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config")
SNAP = os.path.join(CACHE, "_audit", "pg_snapshot")
WL = os.path.join(BASE_DIR, "datas", "datas", "workloads")


def load_est(p):
    v = [json.loads(l) for l in open(p, encoding="utf-8")]
    v = [d for d in v if d["log_est"] is not None]
    v.sort(key=lambda d: d["i"])
    return {d["i"]: d["log_est"] for d in v}


def main(ds="imdb"):
    z = np.load(os.path.join(CACHE, "pg", ds, f"expert_cache_pg_{ds}.npz"), allow_pickle=True)
    pool_yt = np.asarray(z["pool_yt"], float)

    rows = [l.strip().split("||") for l in io.open(os.path.join(WL, "finetune", ds, "workloads.sql"),
                                                   encoding="utf-8", errors="ignore") if l.strip()]
    mask = np.asarray(keep_mask(ds), bool)
    idx = np.where(mask)[0]
    dropped = np.where(~mask)[0]
    print(f"file rows {len(rows)}, mask keeps {int(mask.sum())}, dropped {len(dropped)}", flush=True)
    print(f"pool rows {len(pool_yt)}", flush=True)

    n = min(len(idx), len(pool_yt))
    file_yt = np.array([float(rows[idx[k]][1]) for k in range(n)], float)
    eq = np.isclose(file_yt, pool_yt[:n], rtol=1e-9, atol=1e-6)
    print(f"row-by-row true-cardinality match: {int(eq.sum())}/{n} ({eq.mean():.4f})", flush=True)
    if not eq.all():
        bad = np.where(~eq)[0][:5]
        for b in bad:
            print(f"  mismatch at pool row {b}: file {file_yt[b]} vs stored {pool_yt[b]}", flush=True)

    # what did the mask drop?
    est = load_est(os.path.join(SNAP, f"{ds}_pool_est.jsonl"))
    print(f"recomputed estimates: {len(est)} rows (file has {len(rows)})", flush=True)
    missing = [i for i in range(len(rows)) if i not in est]
    print(f"rows without a recomputed estimate: {len(missing)} -> {missing[:20]}", flush=True)
    print(f"mask-dropped rows: {dropped.tolist()}", flush=True)
    same = set(missing) == set(dropped.tolist())
    print(f"dropped set == missing set: {same}", flush=True)

    out = {
        "dataset": ds, "file_rows": len(rows), "mask_kept": int(mask.sum()),
        "pool_rows": len(pool_yt), "row_match": f"{int(eq.sum())}/{n}",
        "row_match_all": bool(eq.all()),
        "dropped_rows": dropped.tolist(),
        "rows_without_estimate": missing[:50],
        "dropped_equals_missing": bool(same),
    }
    p = os.path.join(SNAP, f"v8_pool_alignment_{ds}.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
