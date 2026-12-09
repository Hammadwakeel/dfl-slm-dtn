"""Pre-registered analysis of the cost-aware SLM agent (docs/cost-aware-plan.md, "Analysis (fixed now)").

Paired over the 9 (dataset, seed) cells, Dirichlet alpha = 0.5, 7-experiment budget:

1. cost of the cost-aware agent vs. the SLM agent: communication (GB), wall-clock (min), peer waiting
   (worker-min) per run; paired t-test and Wilcoxon on the differences, ratio of means;
2. accuracy gain over the run's own initial model vs. each of the 8 literature arms: paired t-test with Holm,
   Wilcoxon, 95% bootstrap CI (the family of scripts/literature_stats.py); secondary: best test accuracy,
   macro-F1 and worst worker;
3. gain vs. the SLM agent (descriptive, 95% CI);
4. the "cost-effective" criterion and the Pareto front (accuracy vs. communication).

    python scripts/costaware_stats.py   # writes docs/evidence/costaware-stats-interleaved-2026-12.{json,md}
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "paper_campaign.py").is_file():  # run from outside the checkout
    ROOT = Path("d:/Lab/MS Research Project/dfl-slm-dtn")
sys.path.insert(0, str(ROOT / "scripts"))
from literature_cost import run_cost  # noqa: E402
from literature_stats import ALPHA, ARMS, DATASETS, SEEDS, TAG, compare, fmt_p, holm, load  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
NEW = "costaware"
NAMES = {NEW: "SLM Agent (cost-aware)", "base": "SLM Agent", **dict(ARMS)}


def cells(api: Api, arm: str) -> dict:
    out = {}
    for ds, _ in DATASETS:
        rs = load(ds, arm)
        for s in SEEDS:
            if s not in rs:
                raise SystemExit(f"missing run: {ds} {arm} seed {s}")
            r = rs[s]
            best = next((x for x in r["steps"] if x.get("validation_accuracy") == r["best_validation_accuracy"]
                         and x.get("test_accuracy") is not None), {})
            cost = run_cost(api, r)
            out[(ds, s)] = {
                "acc": 100 * r["best_test_accuracy"],
                "gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                "f1": 100 * best["test_macro_f1"] if isinstance(best.get("test_macro_f1"), (int, float)) else None,
                "worst_worker": 100 * best["test_min"] if isinstance(best.get("test_min"), (int, float)) else None,
                "comm_gb": cost["comm_gb"], "wall_min": cost["wall_min"], "wait_worker_min": cost["wait_worker_min"],
                "sel_mb": cost["sel_mb_per_worker_round"], "experiments": len(r["steps"]),
            }
    return out


def paired(a: dict, b: dict, key: str) -> dict:
    keys = sorted(a)
    x = np.array([a[k][key] for k in keys], float)
    y = np.array([b[k][key] for k in keys], float)
    d = x - y
    t = stats.ttest_rel(x, y)
    try:
        w = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        w = 1.0
    return {"mean_new": float(x.mean()), "mean_ref": float(y.mean()), "mean_diff": float(d.mean()),
            "ratio_of_means": float(x.mean() / y.mean()) if y.mean() else None, "t": float(t.statistic),
            "p_t": float(t.pvalue), "p_wilcoxon": w, "lower_in": int((d < 0).sum()), "n": len(d)}


def family(new: dict, arms: dict, key: str) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = [dict(arm=a, name=n, **compare(new, arms[a], key, rng)) for a, n in ARMS]
    for r, p in zip(rows, holm([r["p_t"] for r in rows])):
        r["p_holm"], r["significant"] = p, bool(p < ALPHA)
    return rows


def mean(cs: dict, key: str) -> float | None:
    vals = [c[key] for c in cs.values() if c[key] is not None]
    return st.fmean(vals) if vals else None


def main() -> int:
    api = Api("http://127.0.0.1:8000", api_token())
    new = cells(api, NEW)
    base = cells(api, "base")
    arms = {a: cells(api, a) for a, _ in ARMS}
    everyone = {NEW: new, "base": base, **arms}
    summary = {arm: {k: mean(cs, k) for k in ("gain", "acc", "f1", "worst_worker", "comm_gb", "wall_min",
                                               "wait_worker_min", "sel_mb", "experiments")}
               for arm, cs in everyone.items()}
    cost_vs_base = {k: paired(new, base, k) for k in ("comm_gb", "wall_min", "wait_worker_min")}
    gain = family(new, arms, "gain")
    acc = family(new, arms, "acc")
    rng = np.random.default_rng(0)
    vs_base = compare(new, base, "gain", rng)
    close = ("topo_complete", "maestro_llm")
    cost_effective = (
        all(summary[NEW]["comm_gb"] <= summary[a]["comm_gb"] and summary[NEW]["wall_min"] <= summary[a]["wall_min"] for a in close)
        and all(summary[NEW]["gain"] >= summary[a]["gain"] for a in everyone if a != NEW)
    )
    dominated_by = [a for a in everyone if a != NEW and summary[a]["acc"] > summary[NEW]["acc"]
                    and summary[a]["comm_gb"] < summary[NEW]["comm_gb"]]
    n_sig = sum(r["significant"] for r in gain)
    out = {"tag": TAG, "cells": len(new), "summary": summary, "cost_vs_slm_agent": cost_vs_base,
           "gain_family": gain, "accuracy_family": acc, "gain_vs_slm_agent": vs_base,
           "holm_significant_gain_wins": n_sig, "cost_effective": cost_effective, "pareto_dominated_by": dominated_by}
    (EVID / f"costaware-stats-{TAG}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    md = ["# Cost-aware SLM agent: pre-registered analysis", "",
          "Plan: `docs/cost-aware-plan.md` (fixed before data). Generated by `scripts/costaware_stats.py`. Paired over",
          "9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026), Dirichlet α = 0.5, 7-experiment budget.", "",
          "## Per-arm means (9 runs each)", "",
          "| Arm | Gain (pts) | Test acc (%) | Macro-F1 (%) | Worst worker (%) | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Chosen model MB/worker/round | Experiments |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in sorted(everyone, key=lambda a: -summary[a]["gain"]):
        m = summary[arm]
        f = lambda v, nd=2: "–" if v is None else f"{v:.{nd}f}"  # noqa: E731
        md.append(f"| {NAMES[arm]} | {f(m['gain'])} | {f(m['acc'])} | {f(m['f1'])} | {f(m['worst_worker'])} | "
                  f"{f(m['comm_gb'])} | {f(m['wall_min'], 1)} | {f(m['wait_worker_min'], 1)} | {f(m['sel_mb'])} | {f(m['experiments'], 1)} |")
    md += ["", "## 1. Cost: cost-aware vs. SLM agent (paired)", "",
           "| Metric | Cost-aware | SLM agent | Ratio | Lower in | p (t) | p (Wilcoxon) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, label in (("comm_gb", "Data sent (GB)"), ("wall_min", "Wall-clock (min)"), ("wait_worker_min", "Peer wait (worker-min)")):
        r = cost_vs_base[k]
        md.append(f"| {label} | {r['mean_new']:.2f} | {r['mean_ref']:.2f} | {r['ratio_of_means']:.2f} | {r['lower_in']}/{r['n']} | "
                  f"{fmt_p(r['p_t'])} | {fmt_p(r['p_wilcoxon'])} |")
    for title, rows in (("2. Gain over own initial model (test points), primary", gain), ("2b. Best test accuracy (%), secondary", acc)):
        md += ["", f"## {title}", "",
               "| Cost-aware vs. | Mean diff | 95% bootstrap CI | Ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |",
               "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for r in rows:
            md.append(f"| {r['name']} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['base_ahead']}/{r['n']} | "
                      f"{r['t']:.2f} | {fmt_p(r['p_t'])} | {fmt_p(r['p_holm'])} | {fmt_p(r['p_wilcoxon'])} | {'yes' if r['significant'] else 'no'} |")
    md += ["", "## 3. Gain vs. the SLM agent (descriptive)", "",
           f"Mean difference {vs_base['mean_diff']:+.2f} points, 95% CI [{vs_base['ci95'][0]:+.2f}, {vs_base['ci95'][1]:+.2f}], "
           f"cost-aware ahead in {vs_base['base_ahead']}/{vs_base['n']} cells.", "",
           "## 4. Claims", "",
           f"- Holm-significant gain wins: **{n_sig} of {len(ARMS)}**.",
           f"- \"Cost-effective\" (data and wall-clock ≤ complete graph and FL-MAESTRO LLM agents, and mean gain ≥ every arm): "
           f"**{'met' if cost_effective else 'not met'}**.",
           f"- Pareto front (accuracy vs. data sent): "
           + ("**Pareto-optimal** (no arm is both more accurate and cheaper)." if not dominated_by
              else "dominated by " + ", ".join(NAMES[a] for a in dominated_by) + "."), ""]
    (EVID / f"costaware-stats-{TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
