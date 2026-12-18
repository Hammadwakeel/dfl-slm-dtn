"""Pre-registered analysis of part N (docs/ablation-adaptability-plan.md, bbdc63a): the SLM Agent vs. TPE over
the same menu (`direct_tpe`, large model included), alpha = 0.5, 9 paired cells, tag eqmenu-2026-12.

    python scripts/eqmenu_stats.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from klm_stats import best_config, cells  # noqa: E402
from literature_stats import compare, fmt_p  # noqa: E402

EVID = ROOT / "docs" / "evidence"
OUT = "slm-agent-eqmenu-stats-2026-12"


def main() -> int:
    slm, tpe = cells("slm_direct", "eqmenu-2026-12"), cells("direct_tpe", "eqmenu-2026-12")
    keys = sorted(slm)
    reps = {t: cells("slm_direct", t) for t in ("r1-2026-12", "r2-2026-12", "r3-2026-12")} | {"eqmenu-2026-12": slm}
    slm_mean = {k: {m: st.mean(reps[t][k][m] for t in reps) for m in ("acc", "gain")} for k in keys}
    P = compare(slm, tpe, "gain", np.random.default_rng(0))
    S_acc = compare(slm, tpe, "acc", np.random.default_rng(0))
    S_mean = compare(slm_mean, tpe, "gain", np.random.default_rng(0))
    S_trained = compare(slm, tpe, "trained", np.random.default_rng(0))
    S_min = compare(slm, tpe, "minutes", np.random.default_rng(0))
    summary = {a: {m: st.mean(c[k][m] for k in keys) for m in ("acc", "gain", "trained", "minutes")}
               | {"fallback": sum(c[k]["fallback"] for k in keys)} for a, c in (("slm_direct", slm), ("direct_tpe", tpe))}
    res = {"primary_gain": P, "best_acc": S_acc, "vs_mean_of_4_slm_runs": S_mean, "trained": S_trained,
           "minutes": S_min, "summary": summary,
           "cells": {f"{d}/{s}": {"slm_acc": round(slm[(d, s)]["acc"], 2), "tpe_acc": round(tpe[(d, s)]["acc"], 2),
                                  "slm_config": slm[(d, s)]["config"], "tpe_config": tpe[(d, s)]["config"]}
                     for d, s in keys}}
    (EVID / f"{OUT}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def row(name, r):
        return (f"| {name} | {r['mean_diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {fmt_p(r['p_t'])} | "
                f"{fmt_p(r['p_wilcoxon'])} | {r['base_ahead']}/{r['n']} |")
    hdr = "| Comparison (SLM Agent minus TPE) | Mean diff | 95% CI | p (t) | p (Wilcoxon) | SLM Agent ahead |\n|---|---:|---|---:|---:|---:|"
    md = ["# Part N: SLM Agent vs. TPE over the same menu (alpha = 0.5)", "",
          "Pre-registered in docs/ablation-adaptability-plan.md (bbdc63a). 18 runs interleaved, tag eqmenu-2026-12, code bbdc63a.",
          "Both arms choose from the same space (model incl. the large CNN, topology, aggregation, sync, learning rate, batch",
          "size), exchange int8 and deploy the best-validation trial. Gain in test points over the run's own initial model.", "",
          "| Arm | Best test acc | Gain | Configs trained | Minutes | Fallbacks |", "|---|---:|---:|---:|---:|---:|"]
    for a, s in summary.items():
        md.append(f"| {a} | {s['acc']:.2f} | {s['gain']:+.2f} | {s['trained']:.2f} | {s['minutes']:.1f} | {s['fallback']} |")
    md += ["", "## Primary (single pre-registered comparison)", "", hdr, row("Gain", P), "",
           "## Secondary", "", hdr, row("Best test accuracy", S_acc), row("Gain vs. mean of 4 SLM Agent runs (r1-r3, eqmenu)", S_mean),
           row("Configurations trained", S_trained), row("Wall-clock minutes", S_min), "",
           "## Cells", "", "| Cell | SLM Agent acc | SLM Agent config | TPE acc | TPE config |", "|---|---:|---|---:|---|"]
    fmt = lambda c: f"{c['model']}, {c['topology']}, {c['aggregation']}, {c['sync_mode']}, lr x{c['lr_factor']}, bs {c['batch_size']}"
    for c, v in res["cells"].items():
        md.append(f"| {c} | {v['slm_acc']:.2f} | {fmt(v['slm_config'])} | {v['tpe_acc']:.2f} | {fmt(v['tpe_config'])} |")
    (EVID / f"{OUT}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
