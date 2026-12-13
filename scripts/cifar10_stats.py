"""CIFAR-10 generalization (part E): SLM Agent vs. random and fixed configuration, alpha 0.5.

Descriptive only (plan: docs/ablation-adaptability-plan.md, addition E): only seeds whose three arms all
completed are analysed; per-seed values and paired differences, mean +- SD, no significance test.

    python scripts/cifar10_stats.py
"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from literature_cost import run_cost  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
SPLIT, TAG, SEEDS = "dirichlet_a05", "interleaved-2026-12", (17, 42, 2026)
ARMS = ("slm_direct_fix", "slm_direct", "direct_random", "direct_fixed", "topo_complete", "maestro_llm")
ARM_SRC = {"slm_direct_fix": ("slm_direct", "promptfix-2026-12")}
NAMES = {"slm_direct_fix": "SLM Agent (corrected prompt)", "slm_direct": "SLM Agent (wrong model description)", "direct_random": "Random configuration (no SLM)",
         "direct_fixed": "Fixed configuration (no SLM, hindsight)", "topo_complete": "Complete graph", "maestro_llm": "FL-MAESTRO LLM agents"}
OUT = "slm-agent-cifar10-promptfix-stats-2026-12"


def load(key):
    arm, tag = ARM_SRC.get(key, (key, TAG))
    d = json.loads((EVID / f"slmcmp-cifar10-{SPLIT}-{arm}-max7-{tag}.json").read_text(encoding="utf-8"))
    return {r["seed"]: r for r in d["runs"] if r["status"] == "completed"}


def main():
    api = Api("http://127.0.0.1:8000", api_token())
    runs = {a: load(a) for a in ARMS}
    seeds = [s for s in SEEDS if all(s in runs[a] for a in ARMS)]
    cells = {}
    for a in ARMS:
        for s in seeds:
            r = runs[a][s]
            best = next((x for x in r["steps"] if x.get("validation_accuracy") == r["best_validation_accuracy"]
                         and x.get("test_accuracy") is not None), {})
            c = run_cost(api, r)
            cells[(a, s)] = {
                "acc": 100 * r["best_test_accuracy"], "init": 100 * r["baseline_test_accuracy"],
                "gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                "val": 100 * r["best_validation_accuracy"],
                "comm_gb": c["comm_gb"], "wall_min": c["wall_min"], "experiments": len(r["steps"]),
                "config": f"{best.get('topology')}, {best.get('parameter_count')} params",
                "run_id": r["run_id"],
            }
    sd = lambda xs: st.stdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
    summary = {a: {k: (st.fmean(cells[(a, s)][k] for s in seeds), sd([cells[(a, s)][k] for s in seeds]))
                   for k in ("acc", "init", "gain", "comm_gb", "wall_min", "experiments")} for a in ARMS}
    diffs = {b: {k: [cells[("slm_direct_fix", s)][k] - cells[(b, s)][k] for s in seeds] for k in ("acc", "gain")}
             for b in ARMS[1:]}
    configs = {a: dict(Counter(cells[(a, s)]["config"] for s in seeds)) for a in ARMS}
    out = {"split": SPLIT, "tag": TAG, "seeds_analysed": seeds, "seeds_planned": list(SEEDS),
           "cells": {f"{a}|{s}": v for (a, s), v in cells.items()}, "summary": summary, "paired_diffs": diffs,
           "deployed_configs": configs}
    (EVID / f"{OUT}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = ["# SLM Agent: CIFAR-10 with the corrected prompt (part G) vs. parts E and F", "",
          f"Plan: `docs/ablation-adaptability-plan.md`, additions E, F and G (fixed before data). G = SLM Agent with the corrected model description (tag promptfix-2026-12); the E SLM Agent and fixed rows used the wrong description and are shown for reference only. CIFAR-10, split `{SPLIT}`, "
          f"tag `{TAG}`, 20 rounds × 5 epochs. Seeds analysed (all three arms completed): {seeds}. "
          "Descriptive only: n ≤ 3, no significance test.", "",
          "## Per-arm (mean ± SD over seeds)", "",
          "| Arm | Test acc (%) | Initial (%) | Gain (pts) | Data sent (GB) | Wall-clock (min) | Experiments |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    pm = lambda m: f"{m[0]:.2f} ± {m[1]:.2f}"  # noqa: E731
    for a in ARMS:
        m = summary[a]
        md.append(f"| {NAMES[a]} | {pm(m['acc'])} | {pm(m['init'])} | {pm(m['gain'])} | {m['comm_gb'][0]:.2f} | "
                  f"{m['wall_min'][0]:.1f} | {m['experiments'][0]:.1f} |")
    md += ["", "## Per seed: best test accuracy (%) and gain (pts)", "",
           "| Seed | " + " | ".join(f"{NAMES[a]} acc | gain" for a in ARMS) + " |",
           "|---:|" + "---:|---:|" * len(ARMS)]
    for s in seeds:
        md.append(f"| {s} | " + " | ".join(f"{cells[(a, s)]['acc']:.2f} | {cells[(a, s)]['gain']:+.2f}" for a in ARMS) + " |")
    md += ["", "## Paired differences, SLM Agent (corrected prompt) minus other (per seed; mean)", "",
           "| vs. | Metric | " + " | ".join(f"seed {s}" for s in seeds) + " | Mean | SLM Agent ahead |",
           "|---|---|" + "---:|" * len(seeds) + "---:|---:|"]
    for b, ds in diffs.items():
        for k, label in (("acc", "Test acc (pts)"), ("gain", "Gain (pts)")):
            v = ds[k]
            md.append(f"| {NAMES[b]} | {label} | " + " | ".join(f"{x:+.2f}" for x in v)
                      + f" | {st.fmean(v):+.2f} | {sum(x > 0 for x in v)}/{len(v)} |")
    md += ["", "## Deployed configurations (topology, model size)", ""]
    for a, c in configs.items():
        md.append(f"- {NAMES[a]}: " + "; ".join(f"{k} ×{n}" for k, n in c.items()))
    md += ["", "The fixed configuration is the SLM Agent's own most frequent first choice, frozen without feedback "
           "(a hindsight control, not an independent baseline). Every completed seed is reported."]
    (EVID / f"{OUT}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("written", EVID / f"{OUT}.md", "seeds", seeds)


if __name__ == "__main__":
    main()
