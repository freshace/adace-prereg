# -*- coding: utf-8 -*-
"""Switch N curve: choose N on pool-internal slices only, per the pre-registered rule.

Rule (written before this run, see 1129_freeze_decision.md §4):
  * N is chosen on pool-internal 30% slices only; the rule is "smallest N whose
    false-alarm rate is <= 5%" (if none qualifies, fix N = 500 and accept the rate);
  * detection on the benchmark workloads is reported but does not influence N;
  * deployment: one test on the first N queries, then freeze the decision.

Saves: adace/results/experiments_12config/_audit/v8_switch_ncurve.json
"""
from __future__ import annotations

import json
import os
import sys
import zlib

import numpy as np
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, BASE_DIR)

from universal.core.schema_features import FeatureBlock, resolve_block_path  # noqa: E402
from universal.core.selective_fusion import compute_trigger_signal  # noqa: E402

CACHE = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config")
AUDIT = os.path.join(CACHE, "_audit")
BASES = ("pg", "price", "mscn", "deepdb")
DATASETS = ("imdb", "stats", "ergastf1")
P = 0.30
NS = (50, 100, 200, 500, 1000)
REPS = 3
N_BOOT = 800


def cluster_ci(ind, gid, n_boot=N_BOOT, seed=0):
    uniq, inv = np.unique(gid, return_inverse=True)
    buckets = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.RandomState(seed)
    k = len(uniq)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([buckets[j] for j in rng.randint(0, k, size=k)])
        d[b] = ind[idx].mean()
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    rows = []
    for base in BASES:
        for ds in DATASETS:
            z = np.load(os.path.join(CACHE, base, ds, f"expert_cache_{base}_{ds}.npz"), allow_pickle=True)
            pb = FeatureBlock.load(resolve_block_path(base, ds, AUDIT), prefix="pool_")
            tb = FeatureBlock.load(resolve_block_path(base, ds, AUDIT), prefix="test_")
            pgid = pb.join_ids if pb.join_ids is not None else pb.template_ids
            tgid = tb.join_ids if tb.join_ids is not None else tb.template_ids

            sp = compute_trigger_signal("disagree_max", z["pool_yb"], z["pool_Y"])
            st = compute_trigger_signal("disagree_max", z["test_yb"], z["test_Y"])
            tau = float(np.quantile(sp, 1 - P))          # pool-calibrated, never sees test
            I_pool = (sp > tau).astype(float)
            I_test = (st > tau).astype(float)

            # pool-internal 30% slice
            _, ev = train_test_split(np.arange(len(sp)), test_size=0.3, random_state=7)
            I_ev, g_ev = I_pool[ev], pgid[ev]

            for N in NS:
                fa = 0
                for rep in range(REPS):
                    rng = np.random.RandomState(1000 + rep)
                    n = min(N, len(I_ev))
                    idx = rng.permutation(len(I_ev))[:n]
                    lo, hi = cluster_ci(I_ev[idx], g_ev[idx], n_boot=400,
                                        seed=zlib.crc32(f"{base}{ds}{N}{rep}".encode()) % 2**31)
                    if hi < P or lo > P:
                        fa += 1
                det = 0
                for rep in range(REPS):
                    rng = np.random.RandomState(2000 + rep)
                    n = min(N, len(I_test))
                    idx = rng.permutation(len(I_test))[:n]
                    lo, hi = cluster_ci(I_test[idx], tgid[idx], n_boot=400,
                                        seed=zlib.crc32(f"t{base}{ds}{N}{rep}".encode()) % 2**31)
                    if hi < P or lo > P:
                        det += 1
                rows.append({"config": f"{base}/{ds}", "N": N,
                             "false_alarm": f"{fa}/{REPS}", "detect": f"{det}/{REPS}"})
            print(f"{base}/{ds} done", flush=True)

    summary = {}
    for N in NS:
        sub = [r for r in rows if r["N"] == N]
        fa = sum(int(r["false_alarm"].split("/")[0]) for r in sub)
        tot = sum(int(r["false_alarm"].split("/")[1]) for r in sub)
        de = sum(int(r["detect"].split("/")[0]) for r in sub)
        det_tot = sum(int(r["detect"].split("/")[1]) for r in sub)
        summary[str(N)] = {"false_alarm_rate": round(fa / tot, 3),
                           "detection_rate": round(de / det_tot, 3)}
    chosen = None
    for N in NS:
        if summary[str(N)]["false_alarm_rate"] <= 0.05:
            chosen = N
            break
    if chosen is None:
        chosen = 500
    out = {"p": P, "rule": "smallest N with pool-internal false-alarm <= 5%, else N=500",
           "reps_per_config": REPS, "summary": summary, "chosen_N": chosen, "rows": rows}
    p = os.path.join(AUDIT, "v8_switch_ncurve.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=2))
    print("chosen N =", chosen)
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
