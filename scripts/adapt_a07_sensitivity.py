"""Part I sensitivity analysis (docs/ablation-adaptability-plan.md, logged 2026-12-15 13:55).

Three part I FL-MAESTRO runs (MNIST seed 42, FEMNIST seeds 17 and 2026, alpha = 0.7) had one decision that
fell back to the default because the master's SLM service failed. They were re-run with the service fixed
(tag keepalive-2026-12). This repeats part I's primary test (gain over the run's own initial model, SLM Agent
vs. each arm, paired over the 9 cells, Holm over 3) with those 3 cells replaced, next to the original.

    python scripts/adapt_a07_sensitivity.py   # writes docs/evidence/slm-agent-adapt-stats-a07-keepalive-2026-12.{json,md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from literature_stats import ALPHA, DATASETS, SEEDS, compare, fmt_p, holm  # noqa: E402

EVID = ROOT / "docs" / "evidence"
SPLIT, TAG, RERUN_TAG = "dirichlet_a07", "adapt-2026-12", "keepalive-2026-12"
NEW = "slm_direct"
ARMS = [("topo_complete", "Complete graph"), ("maestro_llm", "FL-MAESTRO LLM agents"),
        ("direct_random", "Random configuration (no SLM)")]
RERUN_CELLS = {("mnist", 42), ("femnist", 17), ("femnist", 2026)}
OUT = EVID / f"slm-agent-adapt-stats-a07-{RERUN_TAG}"


def runs(ds: str, arm: str, tag: str) -> dict:
    path = EVID / f"slmcmp-{ds}-{SPLIT}-{arm}-max7-{tag}.json"
    if not path.is_file():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["seed"]: r for r in d["runs"] if r["status"] == "completed"}


def fallbacks(run: dict) -> int:
    return json.dumps(run).count("Agents unavailable")


def cells(arm: str, replace: bool) -> dict:
    out = {}
    for ds, _ in DATASETS:
        orig, rerun = runs(ds, arm, TAG), runs(ds, arm, RERUN_TAG)
        for s in SEEDS:
            r = rerun[s] if replace and arm == "maestro_llm" and (ds, s) in RERUN_CELLS else orig[s]
            out[(ds, s)] = {"gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                            "acc": 100 * r["best_test_accuracy"], "run_id": r["run_id"], "fallbacks": fallbacks(r)}
    return out


def family(replace: bool) -> list[dict]:
    rng = np.random.default_rng(0)
    new = cells(NEW, replace)
    rows = []
    for arm, name in ARMS:
        other = cells(arm, replace)
        c = compare(new, other, "gain", rng)
        rows.append({"arm": arm, "name": name, **c, "ahead": int(sum(new[k]["gain"] > other[k]["gain"] for k in new)),
                     "other_mean_gain": float(np.mean([v["gain"] for v in other.values()])),
                     "other_mean_acc": float(np.mean([v["acc"] for v in other.values()]))})
    for r, p in zip(rows, holm([r["p_t"] for r in rows])):
        r["p_holm"], r["significant"] = p, bool(p < ALPHA and r["mean_diff"] > 0)
    return rows


def main() -> int:
    original, replaced = family(False), family(True)
    per_cell = []
    for ds, s in sorted(RERUN_CELLS):
        o, n = runs(ds, "maestro_llm", TAG)[s], runs(ds, "maestro_llm", RERUN_TAG)[s]
        per_cell.append({"dataset": ds, "seed": s, "original_run": o["run_id"], "original_fallbacks": fallbacks(o),
                         "original_acc": 100 * o["best_test_accuracy"], "rerun": n["run_id"],
                         "rerun_fallbacks": fallbacks(n), "rerun_acc": 100 * n["best_test_accuracy"],
                         "original_gain": 100 * (o["best_test_accuracy"] - o["baseline_test_accuracy"]),
                         "rerun_gain": 100 * (n["best_test_accuracy"] - n["baseline_test_accuracy"])})
    OUT.with_suffix(".json").write_text(json.dumps({"original": original, "with_reruns": replaced,
                                                    "rerun_cells": per_cell}, indent=2), encoding="utf-8")
    lines = ["# Part I sensitivity: FL-MAESTRO cells re-run with a working SLM service", "",
             "Plan: `docs/ablation-adaptability-plan.md`, part I (logged 2026-12-15 13:55, before the re-runs). "
             f"Split `{SPLIT}`; original tag `{TAG}`, re-run tag `{RERUN_TAG}`. The pre-registered result is the "
             "original; this is a sensitivity analysis.", "",
             "## Re-run cells (FL-MAESTRO)", "",
             "| Cell | Original fallbacks | Original test (%) | Re-run fallbacks | Re-run test (%) | Original gain | Re-run gain |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for c in per_cell:
        lines.append(f"| {c['dataset']} seed {c['seed']} | {c['original_fallbacks']} | {c['original_acc']:.2f} | "
                     f"{c['rerun_fallbacks']} | {c['rerun_acc']:.2f} | {c['original_gain']:+.2f} | {c['rerun_gain']:+.2f} |")
    for title, rows in (("Original (pre-registered)", original), ("With the 3 re-run cells", replaced)):
        lines += ["", f"## {title}: gain over own initial model, SLM Agent minus arm", "",
                  "| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for r in rows:
            lines.append(f"| {r['name']} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                         f"{r['ahead']}/9 | {r['t']:.2f} | {fmt_p(r['p_t'])} | {fmt_p(r['p_holm'])} | "
                         f"{fmt_p(r['p_wilcoxon'])} | {'Yes' if r['significant'] else 'No'} |")
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {OUT.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
