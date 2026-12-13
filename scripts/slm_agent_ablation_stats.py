"""Pre-registered analysis of the SLM Agent component ablation (docs/ablation-adaptability-plan.md, rev 2, part A).

Input: docs/evidence/slm-agent-ablation-interleaved-2026-12.json (scripts/ablation_campaign.py --campaign slm_agent).
For each of the 9 (dataset, seed) cells the SLM Agent's deployed configuration was retrained as it is (`full`)
and once without each component it changed. Per cell and component:

* accuracy contribution = test accuracy of `full` - test accuracy of `without <component>` (points);
* one-sample t-test of the contributions against 0, Holm over the components with n >= 3; Wilcoxon signed-rank
  as a sensitivity check; 95% bootstrap CI (10,000 resamples, seed 0);
* noise = |test of `full` - test of the SLM Agent's own campaign run| per cell; a contribution whose mean is
  below the mean noise is reported as "within noise";
* cost of int8 and mesh: data sent (MB per worker per round, total GB), peer waiting and round time of
  `without int8` / `without mesh` against `full`, from the master's per-round worker metrics; paired t-test.

    python scripts/slm_agent_ablation_stats.py   # writes docs/evidence/slm-agent-ablation-stats-interleaved-2026-12.{json,md}
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "literature_stats.py").is_file():  # run from outside the repo while a campaign needs clean code
    ROOT = Path("D:/Lab/MS Research Project/dfl-slm-dtn")
sys.path.insert(0, str(ROOT / "scripts"))
from literature_cost import group, group_cost  # noqa: E402
from literature_stats import ALPHA, fmt_p, holm  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
TAG = "interleaved-2026-12"
SRC = EVID / f"slm-agent-ablation-{TAG}.json"
OUT = EVID / f"slm-agent-ablation-stats-{TAG}"
COMPONENTS = ["without large model", "without mesh", "without int8", "without lr and batch",
              "without aggregation", "without sync"]
COST_COMPONENTS = ["without int8", "without mesh"]
DS_NAMES = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "femnist": "FEMNIST"}
B = 10_000


def one_sample(d: list[float], rng: np.random.Generator) -> dict:
    a = np.array(d, float)
    out = {"n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
           "positive": int((a > 0).sum())}
    if len(a) >= 3:
        out["t"], out["p_t"] = (float(x) for x in stats.ttest_1samp(a, 0.0))
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(a).pvalue)
        except ValueError:
            out["p_wilcoxon"] = 1.0
        boots = rng.choice(a, size=(B, len(a)), replace=True).mean(axis=1)
        out["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def experiment_costs(api: Api, run_id: str) -> dict[str, dict]:
    """Per-label cost of one ablation run's trainings (label = `measures`, or "baseline")."""
    state = api.call("GET", f"/api/supervisor/runs/{run_id}")["state"]
    out = {}
    for e in state.get("experiments", []):
        if e.get("status") != "completed" or not e.get("group_id"):
            continue
        label = e.get("measures") or ("baseline" if e.get("step") == "baseline_training" else None)
        if not label:
            continue
        c = group_cost(group(api, e["group_id"]))
        rounds = c["rounds"]
        out[label] = {
            "gb": c["bytes"] / 1e9,
            "wait_worker_min": c["wait_s"] / 60,
            "mb_per_worker_round": st.fmean(r["mb_per_worker"] for r in rounds) if rounds else None,
            "round_s": st.fmean(r["round_s"] for r in rounds) if rounds else None,
            "train_min": sum(r["round_s"] for r in rounds) / 60 if rounds else None,
        }
    return out


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if r["status"] == "completed"]
    if len(runs) != 9 or d.get("active"):
        raise SystemExit(f"ablation not finished: {len(runs)} of 9 runs completed, active={d.get('active')}")
    rng = np.random.default_rng(0)
    api = Api("http://127.0.0.1:8000", api_token())

    cells, noise = {}, []
    for r in runs:
        key = f"{r['dataset']}/{r['seed']}"
        acc = r["accuracy"]
        full = acc["full"]["test"]
        noise.append(abs(full - r["campaign_final_test"]) * 100)
        cells[key] = {
            "full_test": full * 100, "baseline_test": acc["baseline"]["test"] * 100,
            "campaign_test": r["campaign_final_test"] * 100,
            "contrib": {c: (full - acc[c]["test"]) * 100 for c in COMPONENTS if c in acc and acc[c].get("test") is not None},
            "contrib_val": {c: (acc["full"]["validation"] - acc[c]["validation"]) * 100
                            for c in COMPONENTS if c in acc and acc[c].get("validation") is not None},
            "cost": experiment_costs(api, r["run_id"]),
        }
    mean_noise = st.fmean(noise)

    comps = []
    for c in COMPONENTS:
        vals = {k: v["contrib"][c] for k, v in cells.items() if c in v["contrib"]}
        if not vals:
            continue
        s = one_sample(list(vals.values()), rng)
        s.update({"component": c, "diffs": vals,
                  "by_dataset": {ds: st.fmean(v for k, v in vals.items() if k.startswith(ds + "/"))
                                 for ds in DS_NAMES if any(k.startswith(ds + "/") for k in vals)},
                  "within_noise": abs(s["mean"]) < mean_noise})
        comps.append(s)
    tested = [x for x in comps if x["n"] >= 3]
    for x, p in zip(tested, holm([x["p_t"] for x in tested])):
        x["p_holm"] = p
        x["significant"] = p < ALPHA

    cost = {}
    for c in COST_COMPONENTS:
        pairs = [(v["cost"]["full"], v["cost"][c]) for v in cells.values() if "full" in v["cost"] and c in v["cost"]]
        cost[c] = {}
        for m in ("mb_per_worker_round", "gb", "round_s", "train_min", "wait_worker_min"):
            f = np.array([p[0][m] for p in pairs], float)
            w = np.array([p[1][m] for p in pairs], float)
            t = stats.ttest_rel(f, w)
            cost[c][m] = {"n": len(pairs), "full": float(f.mean()), "without": float(w.mean()),
                          "ratio_full_over_without": float(f.mean() / w.mean()), "p_t": float(t.pvalue),
                          "full_lower_in": int((f < w).sum())}

    result = {"tag": TAG, "source": SRC.name, "cells": cells, "noise": {"per_cell": noise, "mean": mean_noise},
              "components": comps, "cost": cost,
              "test": "one-sample t-test vs 0, Holm over components with n >= 3; Wilcoxon; 95% bootstrap CI (10,000, seed 0)"}
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    L = ["# SLM Agent component ablation: statistics", "",
         f"Source: `{SRC.name}` (9 runs, Dirichlet α=0.5, seeds 17/42/2026). Plan: `docs/ablation-adaptability-plan.md` rev 2, part A.",
         "Contribution = test accuracy of the deployed configuration (`full`) minus test accuracy without the component (points).",
         f"Run-to-run noise (|full − SLM Agent campaign run|): mean {mean_noise:.2f} points.", "",
         "## Accuracy contribution of each component", "",
         "| Component removed | n | Mean (pts) | 95% bootstrap CI | MNIST | Fashion-MNIST | FEMNIST | Positive | p (t) | p (Holm) | p (Wilcoxon) | Significant | Within noise |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for x in comps:
        ci = f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]" if "ci95" in x else "–"
        bd = [f"{x['by_dataset'][ds]:+.2f}" if ds in x["by_dataset"] else "–" for ds in DS_NAMES]
        L.append(f"| {x['component']} | {x['n']} | {x['mean']:+.2f} | {ci} | {' | '.join(bd)} | {x['positive']}/{x['n']} | "
                 f"{fmt_p(x['p_t']) if 'p_t' in x else '–'} | {fmt_p(x['p_holm']) if 'p_holm' in x else '–'} | "
                 f"{fmt_p(x['p_wilcoxon']) if 'p_wilcoxon' in x else '–'} | "
                 f"{('Yes' if x['significant'] else 'No') if 'significant' in x else 'not tested (n < 3)'} | "
                 f"{'Yes' if x['within_noise'] else 'No'} |")
    L += ["", "## Cost of int8 exchange and mesh topology (full vs. without)", "",
          "| Component removed | Metric | Full | Without | Full / without | Full lower in | p (t) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    names = {"mb_per_worker_round": "MB sent per worker per round", "gb": "Data sent (GB, whole training)",
             "round_s": "Round time (s)", "train_min": "Training time (min)", "wait_worker_min": "Peer waiting (worker-min)"}
    for c, ms in cost.items():
        for m, v in ms.items():
            L.append(f"| {c} | {names[m]} | {v['full']:.3f} | {v['without']:.3f} | {v['ratio_full_over_without']:.2f}× | "
                     f"{v['full_lower_in']}/{v['n']} | {fmt_p(v['p_t'])} |")
    L += ["", "## Per cell (test accuracy, %)", "",
          "| Cell | Baseline | Full | Campaign run | " + " | ".join(c.replace("without ", "−") for c in COMPONENTS[:4]) + " |",
          "|---|---:|---:|---:|" + "---:|" * 4]
    for k, v in sorted(cells.items()):
        L.append(f"| {k} | {v['baseline_test']:.2f} | {v['full_test']:.2f} | {v['campaign_test']:.2f} | " +
                 " | ".join(f"{v['contrib'][c]:+.2f}" if c in v["contrib"] else "–" for c in COMPONENTS[:4]) + " |")
    L += ["", "Rules fixed before the data: a component \"contributes\" only with a Holm-significant positive mean; a mean "
          "below the run-to-run noise is \"within noise\". Every cell is reported."]
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written", OUT.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
