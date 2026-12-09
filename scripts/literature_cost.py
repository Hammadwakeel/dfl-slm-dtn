"""Communication and waiting cost of every literature-campaign run (docs/baselines-plan.md: "also reported").

For each run (9 methods x 3 datasets x 3 seeds, slmcmp-*-max7-interleaved-2026-12), every training group the
run started is read from the master's per-round worker metrics (via the backend's /api/slm/results): the full
trainings (baseline and measured or configured trainings), the SLM agent's sweep candidates and NAS finalist
checks. Per run:

* communication: bytes sent by all workers over all rounds of all groups (GB);
* peer waiting: seconds the workers spent waiting for peers' models, summed over workers and rounds (worker-min);
* wall-clock minutes from run start to finish;
* the selected (validation-best) model's per-round cost in its own training group: MB sent per worker per
  round, peer waiting per worker per round (s) and round time (s); this is the cost of using the chosen
  configuration, independent of how much searching found it.

Raw group metrics are cached in logs/cost-cache/ (git-ignored), so a re-run makes no master calls.
Requests are spaced out so a running campaign's Wi-Fi is not congested.

    python scripts/literature_cost.py          # writes docs/evidence/literature-cost-interleaved-2026-12.{json,md}
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
CACHE = ROOT / "logs" / "cost-cache"
TAG = "interleaved-2026-12"
DATASETS = [("mnist", "MNIST"), ("fashion_mnist", "Fashion-MNIST"), ("femnist", "FEMNIST")]
ARMS = [("base", "SLM Agent (ours)"), ("topo_complete", "Complete graph"), ("maestro_llm", "FL-MAESTRO LLM agents"),
        ("hyperband", "Hyperband"), ("config_random", "Random search"), ("topo_ring", "Ring"), ("bo_tpe", "TPE"),
        ("maestro_rules", "FL-MAESTRO rules"), ("fedprox", "FedProx")]
SPACING_S = 0.3


def group(api: Api, gid: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{gid}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    time.sleep(SPACING_S)
    groups = api.call("GET", f"/api/slm/results?group_id={gid}")["groups"]
    g = groups[0] if groups else {}
    # keep only what the cost needs: per-round per-worker traffic and timing
    slim = {"group_id": gid, "kind": g.get("kind"), "topology": g.get("topology"), "runs": [
        {"rounds": [{"round": r.get("round"), "workers": {w: {k: m.get(k) for k in
                     ("bytes_sent", "bytes_received", "peer_wait_seconds", "exchange_seconds", "round_seconds")}
                     for w, m in (r.get("workers") or {}).items()}} for r in run.get("rounds", [])]}
        for run in g.get("runs", [])]}
    path.write_text(json.dumps(slim), encoding="utf-8")
    return slim


def group_cost(g: dict) -> dict:
    sent = wait = 0.0
    per_round = []
    for run in g["runs"]:
        for r in run["rounds"]:
            ws = list(r["workers"].values())
            sent += sum(float(m.get("bytes_sent") or 0) for m in ws)
            wait += sum(float(m.get("peer_wait_seconds") or 0) for m in ws)
            if ws:
                per_round.append({
                    "mb_per_worker": st.fmean(float(m.get("bytes_sent") or 0) for m in ws) / 1e6,
                    "wait_per_worker": st.fmean(float(m.get("peer_wait_seconds") or 0) for m in ws),
                    "round_s": max(float(m.get("round_seconds") or 0) for m in ws),
                })
    return {"bytes": sent, "wait_s": wait, "rounds": per_round}


def minutes(r: dict) -> float:
    a, b = (datetime.fromisoformat(r[k]) for k in ("created_at", "finished_at"))
    return (b - a).total_seconds() / 60


def run_cost(api: Api, r: dict) -> dict:
    state = api.call("GET", f"/api/supervisor/runs/{r['run_id']}")["state"]
    gids = [e["group_id"] for e in state.get("experiments", []) if e.get("group_id") and e.get("status") == "completed"]
    costs = {gid: group_cost(group(api, gid)) for gid in gids}
    best = (state.get("best") or {}).get("group_id")
    sel = costs.get(best, {"rounds": []})["rounds"]
    mean = lambda key: st.fmean(x[key] for x in sel) if sel else None  # noqa: E731
    return {
        "seed": r["seed"], "run_id": r["run_id"], "groups": len(gids), "best_group": best,
        "comm_gb": sum(c["bytes"] for c in costs.values()) / 1e9,
        "wait_worker_min": sum(c["wait_s"] for c in costs.values()) / 60,
        "wall_min": minutes(r),
        "sel_mb_per_worker_round": mean("mb_per_worker"),
        "sel_wait_s_per_worker_round": mean("wait_per_worker"),
        "sel_round_s": mean("round_s"),
        "params": r.get("best_parameter_count"),
    }


def fmt(vals, nd=1):
    vals = [v for v in vals if v is not None]
    return "–" if not vals else (f"{st.fmean(vals):.{nd}f}" if len(vals) == 1 else f"{st.fmean(vals):.{nd}f} ± {st.stdev(vals):.{nd}f}")


def main() -> int:
    api = Api("http://127.0.0.1:8000", api_token())
    out = {"tag": TAG, "datasets": {}}
    for ds, _ in DATASETS:
        out["datasets"][ds] = {}
        for arm, _ in ARMS:
            d = json.loads((EVID / f"slmcmp-{ds}-dirichlet_a05-{arm}-max7-{TAG}.json").read_text(encoding="utf-8"))
            runs = sorted((r for r in d["runs"] if r["status"] == "completed"), key=lambda r: r["seed"])
            out["datasets"][ds][arm] = [run_cost(api, r) for r in runs]
            print(ds, arm, [round(x["comm_gb"], 2) for x in out["datasets"][ds][arm]], flush=True)
    allm = lambda arm, key: st.fmean(r[key] for ds, _ in DATASETS for r in out["datasets"][ds][arm] if r[key] is not None)  # noqa: E731
    keys = ("comm_gb", "wait_worker_min", "wall_min", "sel_mb_per_worker_round", "sel_wait_s_per_worker_round")
    out["overall_mean"] = {arm: {k: allm(arm, k) for k in keys} for arm, _ in ARMS}
    b, c = out["overall_mean"]["base"], out["overall_mean"]["topo_complete"]
    out["claim"] = (f"Cost of the accuracy lead: the SLM agent sends {b['comm_gb'] / c['comm_gb']:.1f}x the data of the complete graph "
                    f"and runs {b['wall_min'] / c['wall_min']:.1f}x longer; its chosen model sends {b['sel_mb_per_worker_round'] / c['sel_mb_per_worker_round']:.1f}x "
                    f"more per round (larger NAS model on a mesh), with similar waiting per round "
                    f"({b['sel_wait_s_per_worker_round']:.1f} vs {c['sel_wait_s_per_worker_round']:.1f} s)")
    (EVID / f"literature-cost-{TAG}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    names = dict(ARMS)
    md = ["# Literature comparison: communication and waiting cost", "",
          "Generated by `scripts/literature_cost.py` from the master's per-round worker metrics of every training group",
          "of each run (full trainings, the SLM agent's sweep candidates and NAS finalist checks). Mean ± SD over seeds",
          "17 / 42 / 2026, Dirichlet α = 0.5, 7-experiment budget.", "",
          "- **Whole run:** total bytes sent by all workers (GB), total peer-waiting time summed over workers",
          "  (worker-minutes), and wall-clock minutes.",
          "- **Selected model:** the per-round cost of training the validation-best configuration, measured in its own",
          "  training: MB sent per worker per round, peer waiting per worker per round (s), and round time (s).", ""]
    for ds, label in DATASETS:
        md += [f"## {label}", "",
               "| Method | Run: comm (GB) | Run: peer wait (worker-min) | Run: wall-clock (min) | Selected: MB / worker / round | Selected: wait s / worker / round | Selected: round time (s) | Params |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, _ in ARMS:
            rs = out["datasets"][ds][arm]
            md.append(f"| {names[arm]} | {fmt([r['comm_gb'] for r in rs], 2)} | {fmt([r['wait_worker_min'] for r in rs])} | "
                      f"{fmt([r['wall_min'] for r in rs])} | {fmt([r['sel_mb_per_worker_round'] for r in rs], 2)} | "
                      f"{fmt([r['sel_wait_s_per_worker_round'] for r in rs], 2)} | {fmt([r['sel_round_s'] for r in rs])} | "
                      f"{fmt([r['params'] for r in rs], 0)} |")
        md.append("")
    md += ["## All 9 runs per method (mean)", "",
           "| Method | Data sent (GB) | Peer waiting (worker-min) | Wall-clock (min) | Chosen model MB / worker / round | Chosen model waiting s / worker / round |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm, _ in ARMS:
        m = out["overall_mean"][arm]
        md.append(f"| {names[arm]} | {m['comm_gb']:.2f} | {m['wait_worker_min']:.1f} | {m['wall_min']:.0f} | "
                  f"{m['sel_mb_per_worker_round']:.2f} | {m['sel_wait_s_per_worker_round']:.2f} |")
    md += ["", "**Reading:** " + out["claim"] + ".", ""]
    (EVID / f"literature-cost-{TAG}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
