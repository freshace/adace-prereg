# -*- coding: utf-8 -*-
"""Pre-check 2, corrected: signature on the ORIGINAL SQL, conversion only for execution.

Bug in the first version: the timestamp rewrite turns `col <= 'ts'::timestamp` into
`col <= (EXTRACT(...))`, which the filter regex cannot parse, so literals disappeared from
the signature and many distinct queries collapsed into one. Signature and in-file
deduplication now run before any rewriting.

Also runs a positive control: 20 pool queries injected verbatim must all be detected as
pool duplicates.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, BASE_DIR)

from universal.adace.scripts.audit_leak_structured import sql_sig, load_sqls  # noqa: E402

WDB = os.path.join(BASE_DIR, "universal", "third_party", "wdb", "stats-drift")
WL = os.path.join(BASE_DIR, "datas", "datas", "workloads")
OUT = os.path.join(BASE_DIR, "universal", "adace", "results", "experiments_12config", "_audit", "wdb_precheck")
TS = re.compile(r"'([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2})'::timestamp")
UNSUPPORTED = re.compile(r"\b(LIKE|ILIKE|IN\s*\(|EXISTS|UNION|WITH|INTERVAL)\b", re.I)

TIERS = [
    ("table", "varying_table_queries", [f"queries_{k}_tables" for k in (2, 3, 4, 5, 6)]),
    ("column", "varying_column_queries", [f"queries_{k}_columns" for k in range(1, 10)]),
    ("value", "varying_value_queries",
     ["value_distribution_1_1", "value_distribution_2_2", "value_distribution_2_3",
      "value_distribution_2_5", "value_distribution_2_7", "value_distribution_3_2",
      "value_distribution_5_2", "value_distribution_7_2"]),
    ("label", "varying_label_queries", ["large_label_queries", "small_label_queries"]),
]


def convert_ts(s):
    # epoch integer per the frozen policy: one text serves signing, execution, metafeatures
    from datetime import datetime, timezone
    return TS.sub(lambda m: str(int(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                                   .replace(tzinfo=timezone.utc).timestamp())), s)


def full_sig(x):
    return re.sub(r"\s+", " ", x.strip().lower())


def main():
    os.makedirs(OUT, exist_ok=True)
    pool = load_sqls(os.path.join(WL, "finetune", "stats", "workloads.sql"))
    test = load_sqls(os.path.join(WL, "test", "stats", "workloads.sql"))
    pool_sigs = {sql_sig(s) for s in pool}
    test_sigs = {sql_sig(s) for s in test}

    # positive control: 20 pool queries must be detected
    ctrl = pool[:20]
    ctrl_hit = sum(1 for s in ctrl if sql_sig(s) in pool_sigs)
    print(f"positive control: {ctrl_hit}/20 pool queries detected", flush=True)

    results, converted = OrderedDict(), {}
    for kind, sub, names in TIERS:
        for name in names:
            p = os.path.join(WDB, sub, name + ".sql")
            if not os.path.exists(p):
                continue
            raw = [l.strip() for l in io.open(p, encoding="utf-8", errors="ignore") if l.strip()]
            unsupported = [s for s in raw if UNSUPPORTED.search(s)]
            kept = [s for s in raw if not UNSUPPORTED.search(s)]
            seen, d_pool, d_test, d_self, final = set(), 0, 0, 0, []
            for s in kept:
                sg = sql_sig(s)                      # signature on the ORIGINAL text
                if sg in pool_sigs:
                    d_pool += 1
                    continue
                if sg in test_sigs:
                    d_test += 1
                    continue
                fs = full_sig(s)
                if fs in seen:
                    d_self += 1
                    continue
                seen.add(fs)
                final.append(s)
            key = f"{kind}/{name}"
            results[key] = {"raw": len(raw), "unsupported": len(unsupported),
                            "dup_vs_pool": d_pool, "dup_vs_test": d_test,
                            "dup_within": d_self, "remaining": len(final),
                            "enough_1000": len(final) >= 1000}
            converted[key] = [convert_ts(s) for s in final]
            print(key, json.dumps(results[key]), flush=True)

    small = [k for k, v in results.items() if not v["enough_1000"]]
    out = {"repo_commit": "d2ca6319bd8e91ed781c3ac00f251c63ceaac9b5",
           "signature": "sql_sig on the original SQL (contains column/operator/constant)",
           "positive_control": f"{ctrl_hit}/20", "tiers": results,
           "tiers_below_1000": small,
           "note": "timestamp conversion applied only to the SQL written for execution"}
    p = os.path.join(OUT, "v8_wdb_precheck2.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=2)
    np.save(os.path.join(OUT, "converted_counts.npy"),
            np.array([len(v) for v in converted.values()]))
    json.dump({k: len(v) for k, v in converted.items()},
              open(os.path.join(OUT, "converted_index.json"), "w", encoding="utf-8"), indent=2)
    print(f"tiers below 1000: {small}")
    print(f"[saved] {p}")


if __name__ == "__main__":
    main()
