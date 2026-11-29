# -*- coding: utf-8 -*-
"""Fix the cross-format blind spot: rewrite timestamps to epoch integers before signing.

Meng's queries carry `'2010-07-19 12:00:00'::timestamp` while the pool carries epoch
integers, so constants never matched and any query with a date predicate looked unique.
Rewriting the literal to its integer epoch *before* signing fixes both that and the
feature-extraction problem (the filter regex can parse a bare integer but not an
`EXTRACT(...)` expression), and lets one SQL text serve signing, execution and metafeature
extraction.

Verifies:
  * equivalence of the new rewrite against the EXTRACT form on the 200 sampled queries;
  * a cross-format positive control: 20 pool queries with date predicates, rewritten to
    the timestamp form, must be detected as pool duplicates;
  * filter-block features are non-degenerate on 20 date-predicate queries.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, BASE_DIR)

from universal.adace.scripts.audit_leak_structured import sql_sig, load_sqls  # noqa: E402
from universal.core.meta_features import MetaFeatureExtractor  # noqa: E402

WDB = os.path.join(BASE_DIR, "universal", "third_party", "wdb", "stats-drift")
WL = os.path.join(BASE_DIR, "datas", "datas", "workloads")
STATS = os.path.join(BASE_DIR, "datas", "datas", "statistics", "test", "stats")
OUT = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config",
                   "_audit", "wdb_precheck")

TS = re.compile(r"'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})'::timestamp")


def to_epoch(lit):
    dt = datetime.strptime(lit, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def rewrite_epoch(sql):
    return TS.sub(lambda m: str(to_epoch(m.group(1))), sql)


def rewrite_extract(sql):
    return TS.sub(lambda m: f"(EXTRACT(EPOCH FROM TIMESTAMP '{m.group(1)}')::bigint)", sql)


def main():
    import pg8000.dbapi as pg
    os.makedirs(OUT, exist_ok=True)
    conn = pg.connect(host="localhost", port=55432, user="postgres",
                      password=os.environ.get("ADACE_PG_PASSWORD", "postgres"), database="stats")
    cur = conn.cursor()
    cur.execute("SET max_parallel_workers_per_gather = 0")

    # --- 1. equivalence of the two rewrites
    sqls = [l.strip() for l in io.open(os.path.join(WDB, "varying_table_queries",
                                                    "queries_2_tables.sql"),
                                       encoding="utf-8", errors="ignore") if l.strip()]
    rng = np.random.RandomState(7)
    idx = np.sort(rng.choice(len(sqls), 200, replace=False))
    mism, checked = 0, 0
    for i in idx:
        try:
            cur.execute(rewrite_epoch(sqls[i]).rstrip().rstrip(";"))
            a = float(cur.fetchone()[0])
            cur.execute(rewrite_extract(sqls[i]).rstrip().rstrip(";"))
            b = float(cur.fetchone()[0])
            checked += 1
            if a != b:
                mism += 1
        except Exception:
            pass
    print(f"equivalence: {checked} checked, {mism} mismatches", flush=True)

    # --- 2. cross-format positive control
    pool = load_sqls(os.path.join(WL, "finetune", "stats", "workloads.sql"))
    pool_sigs = {sql_sig(rewrite_epoch(s)) for s in pool}
    date_pool = [s for s in pool if re.search(r"CreationDate\s*[<>=]", s, re.I)][:20]
    rev = re.compile(r"(CreationDate\s*[<>=]+\s*)(\d{9,11})", re.I)

    def to_ts_form(s):
        def f(m):
            e = int(m.group(2))
            return m.group(1) + "'" + datetime.fromtimestamp(e, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + "'::timestamp"
        return rev.sub(f, s)

    hit = sum(1 for s in date_pool if sql_sig(rewrite_epoch(to_ts_form(s))) in pool_sigs)
    print(f"cross-format control: {hit}/{len(date_pool)} detected", flush=True)

    # --- 3. filter-block usability on rewritten SQL
    import pickle
    hists = pickle.load(open(os.path.join(STATS, "histogram40.pkl"), "rb"))
    fan = pickle.load(open(os.path.join(STATS, "fanout40.pkl"), "rb"))
    sizes = pickle.load(open(os.path.join(STATS, "size.pkl"), "rb"))
    ab = {}
    cp = os.path.join(STATS, "abbrev_col_type.pkl")
    if os.path.exists(cp):
        ab = pickle.load(open(cp, "rb")).get("abbrev", {})
    ts_sizes = {k: int(v.get("size", 1)) if isinstance(v, dict) else int(v) for k, v in sizes.items()}
    ex = MetaFeatureExtractor(table_sizes=ts_sizes, column_histograms=hists,
                              fanout_info=fan, abbrev_map=ab)
    sample = [s for s in sqls if TS.search(s)][:20]
    ok, sels = 0, []
    for s in sample:
        try:
            m = ex.extract_single(rewrite_epoch(s).rstrip().rstrip(";"), 0.0, 0.0)
            if np.isfinite(m).all() and m[3] > 0 and 0 < m[8] <= 1.0:
                ok += 1
                sels.append(float(m[8]))
        except Exception:
            pass
    print(f"metafeature check: {ok}/{len(sample)} usable, s_max range "
          f"[{min(sels):.3f}, {max(sels):.3f}]" if sels else "metafeature check: none", flush=True)
    conn.close()

    out = {"rewrite_equivalence": {"checked": checked, "mismatches": mism},
           "cross_format_control": f"{hit}/{len(date_pool)}",
           "metafeature_usable": f"{ok}/{len(sample)}",
           "s_max_range": [round(min(sels), 4), round(max(sels), 4)] if sels else None,
           "policy": "timestamp literals become integer epoch seconds (UTC) before signing, "
                     "execution and metafeature extraction"}
    json.dump(out, open(os.path.join(OUT, "v8_wdb_crossformat.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
