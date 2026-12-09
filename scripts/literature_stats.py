"""Pre-registered analysis of the literature campaign (docs/baselines-plan.md, "Analysis (fixed now)").

Family of 8 comparisons: base SLM vs. each literature arm, paired over the 9 (dataset, seed) cells.
Primary metric: gain of the validation-selected model over the run's own baseline (test-accuracy points).
Primary test: paired t-test, Holm-corrected over the 8. Sensitivity: Wilcoxon signed-rank.
Each comparison: mean paired difference with a 95% bootstrap CI (10,000 resamples, seed 0).
Absolute best test accuracy is reported with the same tests as a secondary table (not pre-registered as primary).

Usage: python scripts/literature_stats.py   (writes docs/evidence/literature-stats-interleaved-2026-12.{json,md})
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs" / "evidence"
TAG = "interleaved-2026-12"
DATASETS = [("mnist", "MNIST"), ("fashion_mnist", "Fashion-MNIST"), ("femnist", "FEMNIST")]
SEEDS = (17, 42, 2026)
BASE = "base"
ARMS = [
    ("topo_complete", "Complete graph"),
    ("maestro_llm", "FL-MAESTRO LLM agents"),
    ("hyperband", "Hyperband"),
    ("config_random", "Random search"),
    ("topo_ring", "Ring"),
    ("bo_tpe", "TPE"),
    ("maestro_rules", "FL-MAESTRO rules"),
    ("fedprox", "FedProx"),
]
B = 10_000
ALPHA = 0.05


def load(ds, arm):
    path = EVID / f"slmcmp-{ds}-dirichlet_a05-{arm}-max7-{TAG}.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["seed"]: r for r in d["runs"] if r["status"] == "completed"}


def minutes(r):
    a = datetime.fromisoformat(r["created_at"])
    b = datetime.fromisoformat(r["finished_at"])
    return (b - a).total_seconds() / 60


def cells(arm):
    """Per (dataset, seed) cell: gain, absolute accuracy and wall-clock minutes."""
    out = {}
    for ds, _ in DATASETS:
        rs = load(ds, arm)
        for s in SEEDS:
            if s not in rs:
                raise SystemExit(f"missing run: {ds} {arm} seed {s}")
            r = rs[s]
            out[(ds, s)] = {
                "acc": 100 * r["best_test_accuracy"],
                "gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                "min": minutes(r),
            }
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def compare(base, other, key, rng):
    keys = sorted(base)
    d = np.array([base[k][key] - other[k][key] for k in keys])
    t = stats.ttest_rel([base[k][key] for k in keys], [other[k][key] for k in keys])
    try:
        w = stats.wilcoxon(d).pvalue
    except ValueError:
        w = 1.0
    boots = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
        "ci95": [float(lo), float(hi)], "t": float(t.statistic), "p_t": float(t.pvalue),
        "p_wilcoxon": float(w), "base_ahead": int((d > 0).sum()), "n": len(d),
        "diffs": {f"{k[0]}/{k[1]}": round(float(x), 3) for k, x in zip(keys, d)},
    }


def family(base_cells, arm_cells, key):
    rng = np.random.default_rng(0)
    res = [dict(arm=a, name=n, **compare(base_cells, arm_cells[a], key, rng)) for a, n in ARMS]
    for r, p in zip(res, holm([r["p_t"] for r in res])):
        r["p_holm"] = p
        r["significant"] = bool(p < ALPHA)
    return res


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def table(rows, title):
    lines = [f"### {title}", "",
             "| Base SLM vs. | Mean diff (pts) | 95% bootstrap CI | Base ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |",
             "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                     f"{r['base_ahead']}/{r['n']} | {r['t']:.2f} | {fmt_p(r['p_t'])} | {fmt_p(r['p_holm'])} | "
                     f"{fmt_p(r['p_wilcoxon'])} | {'yes' if r['significant'] else 'no'} |")
    return lines


def main():
    base = cells(BASE)
    arms = {a: cells(a) for a, _ in ARMS}
    gain = family(base, arms, "gain")
    acc = family(base, arms, "acc")
    sd = float(np.mean([r["sd_diff"] for r in gain]))
    wall = {a: float(np.mean([c["min"] for c in cs.values()])) for a, cs in [(BASE, base)] + list(arms.items())}
    names = dict(ARMS, base="Base SLM (ours)")
    n_sig = sum(r["significant"] for r in gain)
    out = {"tag": TAG, "cells": len(base), "primary": "gain over own baseline (test points)",
           "test": "paired t-test, Holm over 8; Wilcoxon sensitivity; 95% bootstrap CI (10,000, seed 0)",
           "gain": gain, "accuracy": acc, "mean_sd_of_paired_diff_gain": sd, "wall_clock_min": wall,
           "claim_all_significant": n_sig == len(ARMS)}
    (EVID / f"literature-stats-{TAG}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = ["# Literature comparison: statistical tests", "",
          "Pre-registered in `docs/baselines-plan.md` (\"Analysis (fixed now)\"). Base SLM (qwen3.5:4b, not fine-tuned) vs. 8 literature arms,",
          "paired over 9 (dataset, seed) cells: MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026, Dirichlet α = 0.5, 7-experiment budget.",
          "Generated by `scripts/literature_stats.py` from the `slmcmp-*-" + TAG + ".json` evidence files.", "",
          "Positive difference = base SLM higher. Holm correction over the 8 comparisons, α = 0.05.", ""]
    md += table(gain, "Primary: gain over the run's own initial model (test-accuracy points)") + [""]
    md += table(acc, "Secondary: best test accuracy (%)") + [""]
    md += ["### Wall-clock minutes per run (mean of 9 cells)", "", "| Arm | Minutes |", "|---|---:|"]
    md += [f"| {names[a]} | {m:.1f} |" for a, m in sorted(wall.items(), key=lambda x: x[1])] + [""]
    md += ["### Reading", "",
           f"- Holm-significant wins on the primary metric: **{n_sig} of {len(ARMS)}**"
           + (" (" + ", ".join(r["name"] for r in gain if r["significant"]) + ")." if n_sig else "."),
           f"- Not significant: " + (", ".join(f"{r['name']} ({r['mean_diff']:+.2f} pts, Holm p = {fmt_p(r['p_holm'])})" for r in gain if not r["significant"]) or "none") + ".",
           f"- Mean SD of the paired gain difference: {sd:.2f} points, larger than the 1.70 the plan assumed, so the minimum detectable "
           f"effect is larger than the planned 1.8 / 2.6 points (about {sd * 1.07:.1f} unadjusted and {sd * 1.53:.1f} at the smallest Holm level, "
           "n = 9, 80% power). Smaller differences are undetectable here, not \"equal\".",
           f"- Cost: the base SLM takes {wall[BASE]:.0f} min per run vs. {min(v for a, v in wall.items() if a != BASE):.0f}-"
           f"{max(v for a, v in wall.items() if a != BASE):.0f} min for the other arms (its NAS and sweep candidates are extra short trainings "
           "inside the same 7-experiment budget, plus SLM latency).",
           "- Per the plan, \"the base SLM beats the published methods\" is claimed only if every comparison is Holm-significant: "
           + ("**met**." if n_sig == len(ARMS) else "**not met**; results are reported arm by arm."), ""]
    (EVID / f"literature-stats-{TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
