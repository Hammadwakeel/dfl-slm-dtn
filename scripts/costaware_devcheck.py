"""Development check of the cost-aware SLM agent (docs/cost-aware-plan.md, "Development check").

Prints only decisions, validation accuracy and cost of each finished cost-aware run next to the SLM agent's
run on the same cell. Test accuracy is deliberately not printed: it is inspected only after all 9 runs.

    python scripts/costaware_devcheck.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "paper_campaign.py").is_file():  # run from outside the checkout
    ROOT = Path("d:/Lab/MS Research Project/dfl-slm-dtn")
sys.path.insert(0, str(ROOT / "scripts"))
from literature_cost import run_cost  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
TAG = "interleaved-2026-12"
DATASETS = ("femnist", "fashion_mnist", "mnist")


def runs(ds: str, arm: str) -> dict[int, dict]:
    path = EVID / f"slmcmp-{ds}-dirichlet_a05-{arm}-max7-{TAG}.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["seed"]: r for r in data["runs"] if r["status"] == "completed"}


def main() -> int:
    api = Api("http://127.0.0.1:8000", api_token())
    for ds in DATASETS:
        for seed, run in sorted(runs(ds, "costaware").items()):
            base = runs(ds, "base").get(seed)
            cost_new, cost_old = run_cost(api, run), run_cost(api, base) if base else None
            print(f"== {ds} seed {seed}: outcome {run['outcome']}")
            for step in run["steps"]:
                print(f"   {step['step'][:20]:20} {str(step.get('topology'))[:14]:14} "
                      f"params {step.get('parameter_count')!s:7} val {step.get('validation_accuracy')} "
                      f"{'' if step.get('accepted') is None else ('kept' if step.get('accepted') else 'reverted')}")
            for d in run.get("decisions", []):
                print("   >", d["message"][:150])
            print(f"   best val {run['best_validation_accuracy']:.4f} (SLM agent {base['best_validation_accuracy']:.4f})" if base else "")
            complete = runs(ds, "topo_complete").get(seed)
            if complete:
                cc = run_cost(api, complete)
                print(f"   complete graph: best val {complete['best_validation_accuracy']:.4f}, comm {cc['comm_gb']:.3f} GB, "
                      f"wall {cc['wall_min']:.1f} min")
            if cost_old:
                print(f"   comm {cost_new['comm_gb']:.3f} GB (SLM agent {cost_old['comm_gb']:.3f}), "
                      f"wall {cost_new['wall_min']:.1f} min ({cost_old['wall_min']:.1f}), "
                      f"wait {cost_new['wait_worker_min']:.1f} worker-min ({cost_old['wait_worker_min']:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
