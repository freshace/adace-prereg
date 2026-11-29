# AdaCE — pre-registration package

Externally timestamped record of the design decisions and data pre-checks for two
post-freeze analyses:

1. **Base-estimate sensitivity** — retrain on a freshly frozen `ANALYZE` snapshot for
   IMDB and Stats, evaluate on the original test sets.
2. **External drift validation** — evaluate the Stats model from analysis 1 on the
   workload-drift benchmark of Meng et al. (SIGMOD 2026).

## Why this repository exists

The main manuscript's numbers are frozen. Anything decided after that freeze must be
provably decided *before* looking at the results of these two analyses. Git and GitHub
provide the timestamp; the content shows the order of events.

## Files

| File | Content |
|---|---|
| `1129_preregistration.md` | The pre-registration: frozen parameters, both analyses, statistics, decision rules, reporting commitments, pipeline checks, and every deviation with its cause and time |
| `1129_freeze_decision.md` | Design freeze record: five-seed medians, trigger-score choice, base-estimate provenance, the parallel-plan bug |
| `1129_preregistration.sha256` | Content hash of the pre-registration at 2026-11-29 16:10 |
| `scripts/` | Pipeline check, pool alignment, PG estimate recomputation, drift-workload pre-checks, switch sample-size curve |
| `outputs/` | Results of those checks (alignment 49,982/49,982; flow check 5/5; truth consistency median log diff 0.00; 24-tier dedup table) |

## Timeline (all before any analysis result)

| Time | Event |
|---|---|
| 16:10 | Pre-registration frozen and hashed |
| 16:14 | Committed |
| 16:20 | Pipeline check passed (5/5), two pipeline bugs fixed |
| 17:45 | Pool alignment switched to the dedup mask |
| 20:30 | Drift benchmark located; commit `d2ca631` recorded; truth consistency verified |
| 20:45 | Deviation 1 logged — in-file dedup signature |
| 21:20 | Deviation 2 logged — cross-format timestamp constants |

## Third-party data

Drift workloads come from [`mzz235711/Workload-Drift-Benchmark`](https://github.com/mzz235711/Workload-Drift-Benchmark)
(commit `d2ca6319bd8e91ed781c3ac00f251c63ceaac9b5`). **That repository declares no license.**
Their workload files are not redistributed here; only download-and-rewrite scripts and
SHA256 hashes are provided. True cardinalities used in our analyses are recomputed locally
on a frozen snapshot, which we verify agrees with their published values.
