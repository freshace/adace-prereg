# -*- coding: utf-8 -*-
"""Pre-check 1: are Meng's drift workloads computed on the same STATS snapshot we use?

Compares a sample of their published true cardinalities against COUNT(*) executed on our
local frozen PostgreSQL instance. Agreement means the data snapshot matches, which is the
precondition for reusing their truths. Also records row counts of the key tables.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, BASE_DIR)

WDB = os.path.join(BASE_DIR, "universal", "third_party", "wdb", "stats-drift")
OUT = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config", "_audit",
                   "wdb_precheck")
PORT = int(os.environ.get("ADACE_PG_PORT", "55432"))


def read_sql(path):
    return [l.strip() for l in io.open(path, encoding="utf-8", errors="ignore") if l.strip()]


def read_truth(path):
    """Rows look like  tables#joins#predicates#true_card  --- truth is the last field."""
    out = []
    for line in io.open(path, encoding="utf-8", errors="ignore"):
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("#")
        try:
            out.append(float(parts[-1]))
        except (ValueError, IndexError):
            out.append(np.nan)
    return np.array(out, float)


def main():
    os.makedirs(OUT, exist_ok=True)
    import pg8000.dbapi as pg
    conn = pg.connect(host="localhost", port=PORT, user="postgres",
                      password=os.environ.get("ADACE_PG_PASSWORD", "postgres"), database="stats")
    cur = conn.cursor()
    cur.execute("SET max_parallel_workers_per_gather = 0")

    rows_report = {}
    cur.execute("select 'comments', count(*) from comments union all select 'posts', count(*) from posts "
                "union all select 'users', count(*) from users union all select 'badges', count(*) from badges "
                "union all select 'votes', count(*) from votes")
    for name, n in cur.fetchall():
        rows_report[name] = int(n)
    print("local table rows:", rows_report, flush=True)

    report = {}
    for rel, n_sample in (("varying_table_queries/queries_2_tables", 200),
                          ("varying_column_queries/queries_1_columns", 200),
                          ("varying_value_queries/value_distribution_1_1", 100)):
        sql_path = os.path.join(WDB, rel + ".sql")
        csv_path = os.path.join(WDB, rel + ".csv")
        if not (os.path.exists(sql_path) and os.path.exists(csv_path)):
            continue
        sqls, truths = read_sql(sql_path), read_truth(csv_path)
        n = min(len(sqls), len(truths))
        rng = np.random.RandomState(7)
        idx = np.sort(rng.choice(n, size=min(n_sample, n), replace=False))
        diffs, fails = [], 0
        t0 = time.time()
        for i in idx:
            try:
                cur.execute(sqls[i].rstrip().rstrip(";"))
                got = float(cur.fetchone()[0])
                if truths[i] > 0:
                    diffs.append(float(np.log(max(got, 1.0)) - np.log(max(truths[i], 1.0))))
            except Exception:
                fails += 1
        d = np.asarray(diffs, float)
        report[rel] = {
            "n_queries": int(n), "n_sampled": int(len(idx)), "n_failed": int(fails),
            "median_log_diff": round(float(np.median(d)), 5) if len(d) else None,
            "p95_abs_log_diff": round(float(np.percentile(np.abs(d), 95)), 5) if len(d) else None,
            "share_exact": round(float(np.mean(np.abs(d) < 1e-6)), 4) if len(d) else None,
            "seconds": round(time.time() - t0, 1),
        }
        print(rel, json.dumps(report[rel]), flush=True)
    conn.close()

    out = {"repo": "mzz235711/Workload-Drift-Benchmark",
           "commit": "d2ca6319bd8e91ed781c3ac00f251c63ceaac9b5",
           "license": "none declared in the repository",
           "local_table_rows": rows_report,
           "comparison": report}
    p = os.path.join(OUT, "v8_wdb_precheck1.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
