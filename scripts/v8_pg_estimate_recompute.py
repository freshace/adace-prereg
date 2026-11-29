# -*- coding: utf-8 -*-
"""Recompute PG estimates on the frozen ANALYZE snapshot (option A).

Reads queries from the workload files, issues EXPLAIN (FORMAT JSON), descends past the
Aggregate node and stores the estimated row count. Appends to a JSONL so the run can be
resumed, and writes a finished .npz with (index, log_est) aligned to the input file.

Usage:
  python v8_pg_estimate_recompute.py --db imdb --part test --limit 200     # speed probe
  python v8_pg_estimate_recompute.py --db imdb --part pool                 # full pool
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WL = os.path.join(BASE_DIR, "datas", "datas", "workloads")
OUT = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config", "_audit", "pg_snapshot")
PORT = int(os.environ.get("ADACE_PG_PORT", "55432"))


def iter_sql(path):
    for i, line in enumerate(io.open(path, encoding="utf-8", errors="ignore")):
        parts = [p.strip() for p in line.strip().split("||")]
        if parts and parts[0]:
            yield i, parts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--part", choices=("pool", "test"), default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = (os.path.join(WL, "test", args.db, "workloads.sql") if args.part == "test"
           else os.path.join(WL, "finetune", args.db, "workloads.sql"))
    if not os.path.exists(src):
        raise SystemExit(f"missing {src}")
    os.makedirs(OUT, exist_ok=True)
    tag = f"{args.db}_{args.part}"
    jsonl = os.path.join(OUT, f"{tag}_est.jsonl")

    done = set()
    if os.path.exists(jsonl):
        for line in io.open(jsonl, encoding="utf-8"):
            try:
                done.add(json.loads(line)["i"])
            except Exception:
                pass
    print(f"[{tag}] resume: {len(done)} rows already done", flush=True)

    import pg8000.dbapi as pg
    conn = pg.connect(host="localhost", port=PORT, user="postgres",
                      password=os.environ.get("ADACE_PG_PASSWORD", "postgres"), database=args.db)
    cur = conn.cursor()
    # Parallel plans report per-worker row estimates below Gather, which silently divides
    # the cardinality by the parallel divisor (~2.4 with two workers, ln 2.4 = 0.875).
    # Disable parallel plans so the stored estimate is the serial one, the convention used
    # by cardinality-estimation benchmarks.
    cur.execute("SET max_parallel_workers_per_gather = 0")
    cur.execute("SET max_parallel_workers = 0")
    t0 = time.time()
    n = 0
    fail = 0
    with io.open(jsonl, "a", encoding="utf-8") as fh:
        for i, sql in iter_sql(src):
            if i in done:
                continue
            if args.limit and n >= args.limit:
                break
            try:
                cur.execute("EXPLAIN (FORMAT JSON) " + sql.rstrip().rstrip(";"))
                plan = cur.fetchone()[0]
                plan = json.loads(plan) if isinstance(plan, str) else plan
                node = plan[0]["Plan"]
                while node.get("Node Type") in ("Aggregate", "Finalize Aggregate", "Gather", "Gather Merge") and node.get("Plans"):
                    node = node["Plans"][0]
                rows = float(node["Plan Rows"])
            except Exception:
                rows = -1.0
                fail += 1
            fh.write(json.dumps({"i": i, "log_est": float(np.log(max(rows, 1.0))) if rows > 0 else None}) + "\n")
            n += 1
            if n % 200 == 0:
                el = time.time() - t0
                print(f"[{tag}] {n} queries, {el:.0f}s, {n/el:.1f} q/s, fail {fail}", flush=True)
    conn.close()
    el = time.time() - t0
    print(f"[{tag}] finished {n} in {el:.0f}s ({n/max(el,1e-9):.1f} q/s), failures {fail}", flush=True)


if __name__ == "__main__":
    main()
