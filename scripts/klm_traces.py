"""Save the SLM Agent's per-decision trace (latency, calls, repairs, model) of the 45 part K/L/M runs.

The backend keeps it in each run's state (`direct_trace`); the campaign evidence files do not. This copies it
into docs/evidence/slm-agent-klm-traces-2026-12.json so that scripts/klm_stats.py works offline.

    python scripts/klm_traces.py [--api http://127.0.0.1:8000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from literature_stats import DATASETS  # noqa: E402
from paper_campaign import Api, api_token  # noqa: E402

EVID = ROOT / "docs" / "evidence"
RUNS = [("slm_direct", t) for t in ("r1-2026-12", "r2-2026-12", "r3-2026-12")] + \
       [("slm_direct_phi", "r1-2026-12"), ("slm_direct_notwin", "r1-2026-12")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    api = Api(ap.parse_args().api, api_token())
    out = []
    for arm, tag in RUNS:
        for ds, _ in DATASETS:
            d = json.loads((EVID / f"slmcmp-{ds}-dirichlet_a05-{arm}-max7-{tag}.json").read_text(encoding="utf-8"))
            for r in d["runs"]:
                if r["status"] != "completed":
                    continue
                run = api.call("GET", f"/api/supervisor/runs/{r['run_id']}")
                trace = (run.get("state") or {}).get("direct_trace") or []
                out.append({"arm": arm, "tag": tag, "dataset": ds, "seed": r["seed"], "run_id": r["run_id"],
                            "trace": trace})
    (EVID / "slm-agent-klm-traces-2026-12.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(out), "runs,", sum(len(x["trace"]) for x in out), "decisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
