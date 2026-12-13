"""Pre-registered analysis of parts B and C of docs/ablation-adaptability-plan.md (rev 2).

SLM Agent (`slm_direct`) vs. each comparison arm, paired over the 9 (dataset, seed) cells of one split and tag:

* primary: gain over the run's own initial model (test points); paired t-test, Holm over the comparison arms;
  Wilcoxon signed-rank; 95% bootstrap CI (10,000 resamples, seed 0);
* secondary: best test accuracy (same tests);
* descriptive: data sent, wall-clock, peer waiting (paired t-test), the configurations the SLM Agent deployed.

    python agent_pair_stats.py --split dirichlet_a05 --tag interleaved-2026-12 --arms direct_random direct_fixed \
        --out slm-agent-controls-stats-interleaved-2026-12 --title "Decision-maker ablation (part B)"
    python agent_pair_stats.py --split dirichlet_a01 --tag adapt-2026-12 --arms topo_complete maestro_llm \
        --out slm-agent-adapt-stats-a01-2026-12 --title "Adaptability at alpha = 0.1 (part C)"
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "paper_campaign.py").is_file():  # run from outside the checkout
    ROOT = Path("d:/Lab/MS Research Project/dfl-slm-dtn")
sys.path.insert(0, str(ROOT / "scripts"))
from costaware_stats import paired  # noqa: E402
from literature_cost import run_cost  # noqa: E402
from literature_stats import ALPHA, DATASETS, SEEDS, compare, fmt_p, holm  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
NEW = "slm_direct"
NAMES = {NEW: "SLM Agent", "direct_random": "Random configuration (no SLM)",
         "direct_fixed": "Fixed configuration (no SLM)", "topo_complete": "Complete graph",
         "maestro_llm": "FL-MAESTRO LLM agents"}
COST = (("comm_gb", "Data sent (GB)"), ("wall_min", "Wall-clock (min)"), ("wait_worker_min", "Peer wait (worker-min)"))


def load(ds: str, split: str, arm: str, tag: str) -> dict:
    path = EVID / f"slmcmp-{ds}-{split}-{arm}-max7-{tag}.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["seed"]: r for r in d["runs"] if r["status"] == "completed"}


def cells(api: Api, split: str, arm: str, tag: str) -> dict:
    out = {}
    for ds, _ in DATASETS:
        rs = load(ds, split, arm, tag)
        for s in SEEDS:
            if s not in rs:
                raise SystemExit(f"missing run: {ds} {split} {arm} seed {s}")
            r = rs[s]
            best = next((x for x in r["steps"] if x.get("validation_accuracy") == r["best_validation_accuracy"]
                         and x.get("test_accuracy") is not None), {})
            cost = run_cost(api, r)
            out[(ds, s)] = {
                "acc": 100 * r["best_test_accuracy"],
                "gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                "comm_gb": cost["comm_gb"], "wall_min": cost["wall_min"], "wait_worker_min": cost["wait_worker_min"],
                "experiments": len(r["steps"]),
                "config": {k: best.get(k) for k in ("topology", "aggregation", "sync_mode", "parameter_count")},
            }
    return out


def family(new: dict, arms: dict, key: str) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = [dict(arm=a, name=NAMES.get(a, a), **compare(new, arms[a], key, rng)) for a in arms]
    for r, p in zip(rows, holm([r["p_t"] for r in rows])):
        r["p_holm"], r["significant"] = p, bool(p < ALPHA)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--new-tag", default=None, help="tag of the SLM Agent runs (default: --tag)")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    a = ap.parse_args()
    api = Api("http://127.0.0.1:8000", api_token())
    new = cells(api, a.split, NEW, a.new_tag or a.tag)
    arms = {x: cells(api, a.split, x, a.tag) for x in a.arms}
    everyone = {NEW: new, **arms}
    summary = {arm: {k: st.fmean(c[k] for c in cs.values()) for k in ("gain", "acc", "comm_gb", "wall_min",
                                                                       "wait_worker_min", "experiments")}
               for arm, cs in everyone.items()}
    per_ds = {arm: {ds: {k: st.fmean(c[k] for (d, _), c in cs.items() if d == ds) for k in ("acc", "gain")}
                    for ds, _ in DATASETS} for arm, cs in everyone.items()}
    gain, acc = family(new, arms, "gain"), family(new, arms, "acc")
    cost = {x: {k: paired(new, arms[x], k) for k, _ in COST} for x in arms}
    configs = {arm: dict(Counter(f"{c['config']['topology']}, {c['config']['parameter_count']} params"
                                 for c in cs.values())) for arm, cs in everyone.items()}
    out = {"split": a.split, "tag": a.tag, "cells": len(new), "summary": summary, "per_dataset": per_ds,
           "gain_family": gain, "accuracy_family": acc, "cost": cost, "deployed_configs": configs,
           "holm_over": len(arms)}
    (EVID / f"{a.out}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    f = lambda v, nd=2: "–" if v is None else f"{v:.{nd}f}"  # noqa: E731
    md = [f"# SLM Agent: {a.title}", "",
          f"Plan: `docs/ablation-adaptability-plan.md` rev 2 (fixed before data). Split `{a.split}`, tag `{a.tag}`; "
          f"paired over 9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026); Holm over {len(arms)}.", "",
          "## Per-arm means (9 runs each)", "",
          "| Arm | Gain (pts) | Test acc (%) | MNIST | Fashion-MNIST | FEMNIST | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Experiments |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in sorted(everyone, key=lambda x: -summary[x]["gain"]):
        m = summary[arm]
        md.append(f"| {NAMES.get(arm, arm)} | {f(m['gain'])} | {f(m['acc'])} | "
                  + " | ".join(f(per_ds[arm][ds]["acc"]) for ds, _ in DATASETS)
                  + f" | {f(m['comm_gb'])} | {f(m['wall_min'], 1)} | {f(m['wait_worker_min'], 1)} | {f(m['experiments'], 1)} |")
    for title, rows in (("Gain over own initial model (test points), primary", gain),
                        ("Best test accuracy (%), secondary", acc)):
        md += ["", f"## {title}", "",
               "| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |",
               "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for r in rows:
            md.append(f"| {r['name']} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                      f"{r['base_ahead']}/{r['n']} | {r['t']:.2f} | {fmt_p(r['p_t'])} | {fmt_p(r['p_holm'])} | "
                      f"{fmt_p(r['p_wilcoxon'])} | {'Yes' if r['significant'] else 'No'} |")
    md += ["", "## Cost (descriptive)", "", "| SLM Agent vs. | Metric | SLM Agent | Other | Ratio | SLM Agent lower in | p (t) |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for x, ms in cost.items():
        for k, label in COST:
            v = ms[k]
            md.append(f"| {NAMES.get(x, x)} | {label} | {v['mean_new']:.3f} | {v['mean_ref']:.3f} | "
                      f"{f(v['ratio_of_means'])}× | {v['lower_in']}/{v['n']} | {fmt_p(v['p_t'])} |")
    md += ["", "## Deployed configurations (topology, model size)", ""]
    for arm, c in configs.items():
        md.append(f"- {NAMES.get(arm, arm)}: " + "; ".join(f"{k} ×{n}" for k, n in sorted(c.items(), key=lambda kv: -kv[1])))
    md += ["", "Claim rule fixed before the data: a win is claimed only with a Holm-significant positive difference; "
           "otherwise \"not detected\". Every cell is reported."]
    (EVID / f"{a.out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("written", EVID / f"{a.out}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
