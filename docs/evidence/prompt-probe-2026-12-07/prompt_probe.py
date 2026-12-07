"""Offline prompt probe: send first-decision states with prompt variants straight to Ollama on the master."""
import json, random, subprocess, sys, time
from pathlib import Path
ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "dtn" / "backend")]
import slm_sim
from app.services.supervisor_policy import default_goal
MASTER = "hammad@192.168.11.15"
VARIANTS = {
    "V0_original": None,
    "V1_forbid_topology_en": "Operator instruction: do not change the communication topology in this run; improve the model instead.",
    "V3_suspect_worker": "Operator instruction: worker5 may be sending corrupted model updates; make aggregation robust to one bad peer first.",
    "V4_reversed_tools": None,
}
runs = [r for r in slm_sim.load_evidence() if r.split == "dirichlet_a05"]
runs = sorted(runs, key=lambda r: (r.dataset, r.seed))
rows = []
for model in ("qwen3.5-dfl:4b", "qwen3.5:4b"):
  for run in runs:
    goal = default_goal(dataset=run.dataset, dataset_split=run.split, seed=run.seed, target_accuracy=0.99,
                        max_experiments=7, time_budget_minutes=720, measure_each_step=True)
    sim = slm_sim.Simulator(run, goal, random.Random(run.seed))
    messages, tools, allowed = sim.prompt()
    if True:
        for name, extra in VARIANTS.items():
            msgs = json.loads(json.dumps(messages)); tl = list(tools)
            if extra: msgs[0]["content"] += "\n" + extra
            if name == "V4_reversed_tools": tl = tl[::-1]
            body = {"model": model, "messages": msgs, "tools": tl, "stream": False, "think": False,
                    "options": {"num_ctx": 4096, "num_predict": 512, "temperature": 0.1}, "keep_alive": "10m"}
            t = time.time()
            res = subprocess.run(["ssh", "-o", "BatchMode=yes", MASTER, "curl -s -m 300 localhost:11434/api/chat -d @-"],
                                 input=json.dumps(body), capture_output=True, text=True, timeout=400)
            try:
                msg = json.loads(res.stdout)["message"]
                calls = msg.get("tool_calls") or []
                step = calls[0]["function"]["name"] if calls else "TEXT:" + msg.get("content", "")[:80]
                reason = (calls[0]["function"].get("arguments") or {}).get("reason", "") if calls else ""
            except Exception as e:
                step, reason = f"ERROR {e} {res.stdout[:120]} {res.stderr[:120]}", ""
            row = {"dataset": run.dataset, "seed": run.seed, "model": model, "variant": name, "allowed": allowed,
                   "step": step, "reason": reason, "seconds": round(time.time() - t, 1)}
            rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
  subprocess.run(["ssh", "-o", "BatchMode=yes", MASTER, "ollama stop qwen3.5-dfl:4b; ollama stop qwen3.5:4b; true"], capture_output=True)
OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
