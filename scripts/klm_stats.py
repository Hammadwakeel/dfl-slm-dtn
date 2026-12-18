"""Pre-registered analysis of parts K, L and M (docs/ablation-adaptability-plan.md, fbb4e67).

alpha = 0.5 (dirichlet_a05), MNIST / Fashion-MNIST / FEMNIST, seeds 17, 42, 2026, max 7 experiments.

* K (descriptive): the SLM Agent (`slm_direct`) run three times per cell (tags r1, r2, r3): agreement of the
  deployed configuration (all six settings, and per setting), within-cell SD of gain and best test accuracy,
  ICC(1,1) of gain.
* L (primary): gain of `slm_direct_phi` (Phi-4-mini) minus gain of `slm_direct` r1, paired over 9 cells.
* M (primary): gain of `slm_direct` r1 minus gain of `slm_direct_notwin`, paired over 9 cells.
* L and M: paired t-test, Holm over the two; Wilcoxon; 95% bootstrap CI (10,000 resamples, seed 0).
  Also against the mean of r1-r3.
* Exploratory (not pre-registered, labelled as such): configurations trained per run and wall-clock.

    python scripts/klm_stats.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from literature_stats import ALPHA, DATASETS, SEEDS, compare, fmt_p, holm  # noqa: E402

EVID = ROOT / "docs" / "evidence"
SPLIT = "dirichlet_a05"
OUT = "slm-agent-klm-stats-2026-12"
SETTINGS = ("topology", "aggregation", "sync_mode", "lr_factor", "batch_size", "model")
DEFAULTS = {"topology": "directed_ring", "aggregation": "fedavg", "sync_mode": "semi_sync", "lr_factor": 1.0,
            "batch_size": 32, "model": "small"}
NAMES = {"slm_direct": "SLM Agent (Qwen3.5 4B)", "slm_direct_phi": "SLM Agent with Phi-4-mini",
         "slm_direct_notwin": "SLM Agent without the twin's feedback"}


def load(ds: str, arm: str, tag: str) -> dict:
    d = json.loads((EVID / f"slmcmp-{ds}-{SPLIT}-{arm}-max7-{tag}.json").read_text(encoding="utf-8"))
    return {r["seed"]: r for r in d["runs"] if r["status"] == "completed"}


def best_config(r: dict) -> dict:
    step = next(x for x in r["steps"] if x.get("validation_accuracy") == r["best_validation_accuracy"])
    p = step.get("search_params") or DEFAULTS  # the baseline step trains the default configuration
    return {k: p.get(k) for k in SETTINGS}


def minutes(r: dict) -> float:
    a, b = (datetime.fromisoformat(r[k]) for k in ("created_at", "finished_at"))
    return (b - a).total_seconds() / 60


def cells(arm: str, tag: str) -> dict:
    out = {}
    for ds, _ in DATASETS:
        rs = load(ds, arm, tag)
        for s in SEEDS:
            if s not in rs:
                raise SystemExit(f"missing run: {ds} {arm} {tag} seed {s}")
            r = rs[s]
            out[(ds, s)] = {
                "acc": 100 * r["best_test_accuracy"],
                "gain": 100 * (r["best_test_accuracy"] - r["baseline_test_accuracy"]),
                "trained": sum(1 for x in r["steps"] if x.get("step") == "ablation_training"),
                "minutes": minutes(r),
                "fallback": r.get("fallback_decisions") or 0,
                "repeats": sum("repeated a trained configuration" in d.get("message", "") for d in r["decisions"]),
                "config": best_config(r),
            }
    return out


def icc1(groups: list[list[float]]) -> float:
    k = len(groups[0])
    grand = np.mean([x for g in groups for x in g])
    msb = k * sum((np.mean(g) - grand) ** 2 for g in groups) / (len(groups) - 1)
    msw = sum((x - np.mean(g)) ** 2 for g in groups for x in g) / (len(groups) * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def overhead_rows(arms_all: dict) -> list[str]:
    traces = json.loads((EVID / "slm-agent-klm-traces-2026-12.json").read_text(encoding="utf-8"))
    rows = []
    for label, (arm, tags, cellsets) in arms_all.items():
        runs = [t for t in traces if t["arm"] == arm and t["tag"] in tags]
        dec = [d for t in runs for d in t["trace"]]
        lat = np.array([d["latency_ms"] / 1000 for d in dec])
        per_run = [sum(d["latency_ms"] for d in t["trace"]) / 1000 for t in runs]
        run_min = [c[(t["dataset"], t["seed"])]["minutes"] for t in runs for c in [cellsets[t["tag"]]]]
        share = 100 * sum(per_run) / (60 * sum(run_min))
        models = sorted({m for d in dec for m in d.get("models", [])})
        rows.append(f"| {label} | {len(runs)} | {len(dec)} | {', '.join(models)} | "
                    f"{np.mean([d['calls'] for d in dec]):.2f} | {sum(d['calls'] > 1 for d in dec)} | "
                    f"{sum(len(d.get('repairs') or []) for d in dec)} | {np.median(lat):.1f} | "
                    f"{np.percentile(lat, 95):.1f} | {np.mean(per_run):.1f} | {share:.1f}% |")
    return rows


def main() -> int:
    q = {t: cells("slm_direct", t) for t in ("r1-2026-12", "r2-2026-12", "r3-2026-12")}
    phi, notwin = cells("slm_direct_phi", "r1-2026-12"), cells("slm_direct_notwin", "r1-2026-12")
    q1 = q["r1-2026-12"]
    keys = sorted(q1)
    qmean = {k: {m: st.mean(q[t][k][m] for t in q) for m in ("acc", "gain")} for k in keys}

    # K
    reps = {k: [q[t][k] for t in q] for k in keys}
    agree_all = sum(all(r["config"] == reps[k][0]["config"] for r in reps[k]) for k in keys)
    agree = {s: sum(len({r["config"][s] for r in reps[k]}) == 1 for k in keys) for s in SETTINGS}
    sd_gain = float(np.sqrt(np.mean([st.variance([r["gain"] for r in reps[k]]) for k in keys])))
    sd_acc = float(np.sqrt(np.mean([st.variance([r["acc"] for r in reps[k]]) for k in keys])))
    icc = icc1([[r["gain"] for r in reps[k]] for k in keys])

    # L and M
    rng = np.random.default_rng(0)
    L = compare(phi, q1, "gain", rng)
    M = compare(q1, notwin, "gain", rng)
    for r, p in zip((L, M), holm([L["p_t"], M["p_t"]])):
        r["p_holm"], r["significant"] = p, bool(p < ALPHA)
    rng = np.random.default_rng(0)
    L_mean = compare(phi, qmean, "gain", rng)
    M_mean = compare(qmean, notwin, "gain", rng)
    L_acc = compare(phi, q1, "acc", np.random.default_rng(0))
    M_acc = compare(q1, notwin, "acc", np.random.default_rng(0))
    # exploratory
    E_trained = compare(q1, notwin, "trained", np.random.default_rng(0))
    E_min = compare(q1, notwin, "minutes", np.random.default_rng(0))

    arms_all = {"SLM Agent (Qwen), r1-r3": ("slm_direct", tuple(q), q),
                "Phi-4-mini, r1": ("slm_direct_phi", ("r1-2026-12",), {"r1-2026-12": phi}),
                "No twin feedback, r1": ("slm_direct_notwin", ("r1-2026-12",), {"r1-2026-12": notwin})}
    arms = {"slm_direct r1": q1, "slm_direct_phi": phi, "slm_direct_notwin": notwin}
    summary = {a: {m: st.mean(c[k][m] for k in keys) for m in ("acc", "gain", "trained", "minutes")}
               | {"fallback": sum(c[k]["fallback"] for k in keys), "repeats": sum(c[k]["repeats"] for k in keys)}
               for a, c in arms.items()}
    res = {"K": {"config_identical_cells": agree_all, "per_setting_identical_cells": agree, "n_cells": len(keys),
                 "pooled_within_cell_sd_gain": sd_gain, "pooled_within_cell_sd_acc": sd_acc, "icc1_gain": icc},
           "L": L, "M": M, "L_vs_mean_r1_r3": L_mean, "M_vs_mean_r1_r3": M_mean, "L_best_acc": L_acc,
           "M_best_acc": M_acc, "exploratory_trained_configs_r1_minus_notwin": E_trained,
           "exploratory_minutes_r1_minus_notwin": E_min, "summary": summary,
           "cells": {f"{ds}/{s}": {"qwen_r1_r2_r3_acc": [round(q[t][(ds, s)]["acc"], 2) for t in q],
                                   "phi_acc": round(phi[(ds, s)]["acc"], 2),
                                   "notwin_acc": round(notwin[(ds, s)]["acc"], 2),
                                   "qwen_configs": [q[t][(ds, s)]["config"] for t in q],
                                   "phi_config": phi[(ds, s)]["config"], "notwin_config": notwin[(ds, s)]["config"]}
                     for ds, s in keys}}
    (EVID / f"{OUT}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def row(name, r):
        return (f"| {name} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {fmt_p(r['p_t'])} | "
                f"{fmt_p(r['p_holm']) if 'p_holm' in r else '-'} | {fmt_p(r['p_wilcoxon'])} | {r['base_ahead']}/{r['n']} |")
    hdr = "| Comparison | Mean diff | 95% CI | p (t) | p (Holm) | p (Wilcoxon) | first ahead |\n|---|---:|---|---:|---:|---:|---:|"
    md = [f"# Parts K, L, M: consistency, second SLM, twin feedback (alpha = 0.5)", "",
          "Pre-registered in docs/ablation-adaptability-plan.md (fbb4e67). 45 runs, code e285984, 0 fallback decisions.",
          "Gain = best test accuracy minus the run's own initial model, in points; 9 paired cells.", "",
          "## Summary per arm (mean over 9 cells)", "",
          "| Arm | Best test acc | Gain | Configs trained | Minutes | Fallbacks | Repeat-twice decisions |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for a, s in summary.items():
        md.append(f"| {a} | {s['acc']:.2f} | {s['gain']:+.2f} | {s['trained']:.2f} | {s['minutes']:.1f} | {s['fallback']} | {s['repeats']} |")
    md += ["", "## L and M (primary, Holm over 2)", "", hdr,
           row("L: Phi-4-mini minus Qwen r1 (gain)", L), row("M: Qwen r1 minus no-twin (gain)", M), "",
           "Secondary (not Holm-corrected):", "", hdr,
           row("L vs mean of Qwen r1-r3 (gain)", L_mean), row("M vs mean of Qwen r1-r3 (gain)", M_mean),
           row("L best test accuracy", L_acc), row("M best test accuracy", M_acc), "",
           "## K: consistency of the SLM Agent over 3 repeat runs (descriptive)", "",
           f"* Deployed configuration identical in all 3 runs: {agree_all}/{len(keys)} cells.",
           "* Per setting identical: " + ", ".join(f"{s} {v}/{len(keys)}" for s, v in agree.items()) + ".",
           f"* Pooled within-cell SD: gain {sd_gain:.2f} points, best test accuracy {sd_acc:.2f} points.",
           f"* ICC(1,1) of gain: {icc:.2f}. Most of the between-cell variance is between datasets, so a high ICC is",
           "  expected; the within-cell SD of best test accuracy is the better read of run-to-run spread. The",
           "  within-cell SD of gain also contains the spread of the run's own initial model.", "",
           "## Exploratory (not pre-registered)", "", hdr,
           row("Configs trained: Qwen r1 minus no-twin", E_trained), row("Minutes: Qwen r1 minus no-twin", E_min), "",
           "Configs trained: the SLM Agent always trained 2 configurations and the no-twin arm always 3, so the",
           "difference is constant (-1 in all 9 cells) and its t-test is degenerate; read it as 9/9, not as a p-value.",
           "Phi-4-mini's 1 configuration includes 2 runs where it repeated a trained configuration twice and the",
           "default configuration was trained again.", "",
           "## SLM overhead per decision (from the backend's decision trace, slm-agent-klm-traces-2026-12.json)", "",
           "| Arm | Runs | Decisions | Model(s) seen | Calls / decision | Second call (repeat) | Repairs | "
           "Latency median (s) | Latency p95 (s) | SLM time / run (s) | Share of run time |",
           "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"] + overhead_rows(arms_all) + ["",
           "Latency is the backend's wall-clock for the whole decision (prompt, master route, Ollama on the master",
           "Jetson, parsing), including a second call when the answer repeated a trained configuration.", "",
           "Memory on the master Jetson (8 GB, measured 2026-12-19 with `ollama ps` after the campaign): Qwen3.5 4B",
           "loaded with a 4,096-token context takes 3.1 GB, 100% on the GPU; the master used 5.9 of 7.6 GB in all.",
           "Phi-4-mini's weights are 2.5 GB on disk (not measured loaded).", "",
           "## Cells (best test accuracy, %)", "",
           "| Cell | Qwen r1 / r2 / r3 | Phi-4-mini | No twin |", "|---|---|---:|---:|"]
    for c, v in res["cells"].items():
        md.append(f"| {c} | {' / '.join(f'{x:.2f}' for x in v['qwen_r1_r2_r3_acc'])} | {v['phi_acc']:.2f} | {v['notwin_acc']:.2f} |")
    (EVID / f"{OUT}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
