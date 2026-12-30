"""Scalability study: N virtual physical AI nodes (20, 50, 100) simulated on one PC.

The eight-Jetson testbed cannot grow to 100 devices, so this script runs the same DFL on N
virtual nodes in one process. Everything that decides accuracy is the testbed's own code:

* data: the dataset's processed train / global-validation / official-test split and the
  testbed's Dirichlet sharding (preprocessing.shard_training_indices) over N nodes;
* models: worker/model_factory.build_dataset_model with the baseline architecture, the SLM
  Agent's large model (slm_direct.large_architecture) and the HPO grid's training settings
  (supervisor_policy._config_architecture); the same initial weights for every trial;
* training: each virtual node keeps its own weights and its own Adam state across rounds
  (the worker compiles once per run), trains its local epochs on its shard, then aggregates
  its own model with the models of its in-neighbours (worker.training_service.topology_senders,
  worker.aggregation.aggregate); peers' models pass through the worker's int8 or float32
  serialization, so quantization error is real;
* decisions: the SLM Agent (slm_direct.propose) and FL-MAESTRO LLM agents
  (maestro_agents.propose) call the same Qwen3.5 4B on the master node; their prompts say
  N virtual nodes instead of 8 Jetson workers, and the per-topology data table uses N.

What is simulated (stated in the paper):
* virtual nodes run one after the other on the PC, so a round's compute time is the slowest
  node's measured training time (devices would train in parallel), plus the time to send
  the round's bytes over one shared 38.13 Mbit/s link (the testbed's measured Wi-Fi);
* all virtual nodes are equally fast and never fail, so sync, semi-sync and async rounds
  receive every peer model and behave the same.

Usage (one run):
  python scripts/scale_sim.py --dataset mnist --nodes 20 --arm slm_direct --seed 42
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "dtn" / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# The TF evaluation venv (Python 3.10) lacks the backend's pure-Python packages (jsonschema,
# Pillow); the system Python 3.10 that runs the backend has them. Appended last, so the venv's
# own numpy and TensorFlow are always used first.
SYSTEM_PYTHON = Path(os.environ.get("SCALE_SYSTEM_PYTHON",
                                    r"C:/Users/Lab System/AppData/Local/Programs/Python/Python310/python.exe"))
if (SYSTEM_PYTHON.parent / "lib" / "site-packages").exists():
    sys.path.append(str(SYSTEM_PYTHON.parent / "lib" / "site-packages"))

import numpy as np  # noqa: E402

try:  # the TF evaluation venv has no Pillow; preprocessing only needs it for image files
    import PIL  # noqa: F401
except ImportError:
    import types

    _pil = types.ModuleType("PIL")
    _pil.Image = types.ModuleType("PIL.Image")  # type: ignore[attr-defined]
    _pil.UnidentifiedImageError = OSError  # type: ignore[attr-defined]
    sys.modules["PIL"] = _pil
    sys.modules["PIL.Image"] = _pil.Image  # type: ignore[attr-defined]

from app.services import maestro_agents, slm_direct  # noqa: E402
from app.services.preprocessing import shard_training_indices  # noqa: E402
from app.services.supervisor_policy import (  # noqa: E402
    CONFIG_LR_FACTORS,
    CONFIG_TRIALS,
    LITERATURE_TOPOLOGIES,
    MAESTRO_LLM_DEFAULT,
    ABLATION_STEP,
    _config_architecture,
    config_space,
    next_search_config,
)
from worker.aggregation import AGGREGATION_RULES, SYNC_MODES, Contribution, aggregate  # noqa: E402
from worker.training_service import (  # noqa: E402
    deserialize_weights,
    serialize_weights,
    topology_neighbours,
    topology_senders,
)

# rounds x local epochs, the same as the testbed campaign (scripts/slm_compare_campaign.py BUDGETS)
DROPPED_DATASETS = ("uci_har",)  # user decision 2026-12-30: UCI HAR is not in the paper
BUDGETS = {"mnist": (5, 3), "fashion_mnist": (10, 5), "femnist": (15, 5), "uci_har": (10, 5), "gtsrb": (15, 5)}
LINK_MBPS = 38.13
ARMS = ("slm_direct", "topo_complete", "maestro_llm", "direct_random", "baseline")  # baseline: simulator check only
INT8_ARMS = ("slm_direct", "direct_random")


# ---------------------------------------------------------------- data

def data_root() -> Path:
    """Datasets live in the main tree (this script may run from a worktree)."""
    for candidate in (ROOT / "data" / "datasets", ROOT.parent / "dfl-slm-dtn" / "data" / "datasets"):
        if (candidate / "mnist").exists():
            return candidate
    raise SystemExit("data/datasets not found")


def load_split(dataset: str) -> dict[str, np.ndarray]:
    runs = sorted(glob.glob(str(data_root() / dataset / "processed" / "run-*")), key=os.path.getmtime)
    if not runs:
        raise SystemExit(f"no processed split for {dataset}")
    out: dict[str, np.ndarray] = {"source": np.array(Path(runs[-1]).name)}
    for part in ("train", "validation", "test"):
        with np.load(Path(runs[-1]) / f"{part}.npz") as data:
            out[f"x_{part}"] = data["images"].astype("float32")
            out[f"y_{part}"] = data["labels"].astype("int32")
    return out


def baseline_architecture(dataset: str) -> dict[str, Any]:
    return json.loads((data_root() / dataset / "models" / "baseline_architecture.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- environment for the SLM

def load_env() -> None:
    """Read the master SLM URL and token from the repo's .env (never printed)."""
    for env_path in (ROOT / ".env", ROOT.parent / "dfl-slm-dtn" / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
            return


def make_model_call() -> Any:
    import urllib.request

    load_env()
    from app.core.config import Settings

    settings = Settings.from_env()

    def call(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"messages": messages, "allow_tools": False}
        request = urllib.request.Request(
            f"{settings.master_slm_url}/agent/model",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {settings.master_slm_token}", "Content-Type": "application/json"},
            method="POST",
        )
        last: Exception | None = None
        # The master keeps the model for 15 min after a call and its own calls time out after
        # 120 s, about as long as a cold load on the Jetson. A 100-node decision comes ~30 min
        # after the last one, so load the model first with a 10 min limit (as the main campaign does).
        try:
            import slm_compare_campaign

            slm_compare_campaign.warm_model(slm_compare_campaign.MODELS["base"])
        except Exception as error:  # noqa: BLE001 - the retries below still apply
            print(f"warm-up failed: {error}", flush=True)
        # The master briefly answers 503 or drops the connection while the main
        # campaign reloads its Ollama model, so retry for about four minutes.
        for _attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    body = json.loads(response.read())
                message = body["message"]
                if isinstance(body.get("model"), str):
                    message = {**message, "_model": body["model"]}
                return message
            except Exception as error:  # noqa: BLE001
                last = error
                time.sleep(30)
        raise RuntimeError(f"SLM call failed: {last}")

    return call


def scale_prompts(nodes: int, degree: dict[str, float]) -> None:
    """The SLM prompts describe N virtual nodes and the degrees of the N-node graphs."""
    offsets = ", ".join(f"i+{o}" for o in _offsets(nodes))
    prompt = slm_direct.SYSTEM_PROMPT.replace("on 8 Jetson workers", f"on {nodes} virtual physical AI nodes")
    prompt = prompt.replace(
        "the exponential graph sends 3/7 of the mesh's data",
        f"the exponential graph sends {degree['exponential']:g}/{degree['mesh']:g} of the mesh's data",
    )
    prompt = prompt.replace(
        "directed_ring 1, chain 1.75, star 1.75 (through one hub), bidirectional_ring 2, exponential 3 "
        "(worker i sends to i+1, i+2, i+4), mesh 7.",
        f"directed_ring {degree['directed_ring']:g}, chain {degree['chain']:.2f}, star {degree['star']:.2f} "
        f"(through one hub), bidirectional_ring {degree['bidirectional_ring']:g}, exponential "
        f"{degree['exponential']:g} (worker i sends to {offsets}), mesh {degree['mesh']:g}.",
    )
    assert "8 Jetson" not in prompt and f"mesh {degree['mesh']:g}." in prompt, "SLM prompt was not scaled"
    slm_direct.SYSTEM_PROMPT = prompt
    original_cost = slm_direct.trial_cost_mb
    slm_direct.trial_cost_mb = lambda p, t, r, d, workers=8: original_cost(p, t, r, d, nodes)  # type: ignore[assignment]

    for name in dir(maestro_agents):
        value = getattr(maestro_agents, name)
        if isinstance(value, str) and "8 Jetson workers" in value:
            setattr(maestro_agents, name, value.replace("8 Jetson workers", f"{nodes} virtual physical AI nodes"))
    original_state = maestro_agents.state_text
    maestro_agents.state_text = lambda *a, **k: original_state(*a, **k).replace(  # type: ignore[assignment]
        "8 Jetson workers", f"{nodes} virtual physical AI nodes")


def _offsets(count: int) -> list[int]:
    offsets, step = [], 1
    while step < count:
        offsets.append(step)
        step *= 2
    return offsets


# ---------------------------------------------------------------- simulator

class VirtualNetwork:
    def __init__(self, dataset: str, nodes: int, split: str, seed: int, threads: int):
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        self.tf = tf
        self.dataset, self.nodes, self.seed = dataset, nodes, seed
        self.data = load_split(dataset)
        self.base = baseline_architecture(dataset)
        self.ids = tuple(f"node{i + 1}" for i in range(nodes))
        self.shards = [np.asarray(s, dtype=np.int64) for s in shard_training_indices(
            self.data["y_train"].tolist(), strategy=split, seed=seed, worker_count=nodes)]
        self.rounds, self.epochs = BUDGETS[dataset]
        if os.environ.get("SCALE_SMOKE"):  # smoke test only: 1 round x 1 epoch, never for results
            self.rounds, self.epochs = 1, 1
        self.degree = {t: float(np.mean([len(topology_neighbours(n, self.ids, t)) for n in self.ids]))
                       for t in slm_direct.TOPOLOGIES}

    def architecture(self, params: dict[str, Any]) -> dict[str, Any]:
        model = slm_direct.model_architecture(self.base, params.get("model", "small"))
        return _config_architecture(model, float(params["lr_factor"]), int(params["batch_size"]))

    def _evaluate(self, model: Any, weights: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        model.set_weights(weights)
        logits = model.predict(x, batch_size=1024, verbose=0)
        predicted = logits.argmax(axis=1)
        return float((predicted == y).mean()), predicted

    def train(self, params: dict[str, Any], compression: str, log: Any) -> dict[str, Any]:
        tf = self.tf
        arch = self.architecture(params)
        shape = tuple(self.base["input_shape"])
        classes = int(self.base.get("num_classes") or len(self.base["classes"]))
        model = __import__("worker.model_factory", fromlist=["x"]).build_dataset_model(
            input_shape=shape, num_classes=classes, architecture=arch, seed=int(self.base.get("initialization_seed", 42)))
        training = arch["training"]
        optimizer = tf.keras.optimizers.Adam(learning_rate=float(training["learning_rate"]))
        model.compile(optimizer=optimizer, loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
        optimizer.build(model.trainable_variables)
        initial_opt = [v.numpy() for v in optimizer.variables]
        initial = model.get_weights()
        weights = {n: [w.copy() for w in initial] for n in self.ids}
        opt_state = {n: [v.copy() for v in initial_opt] for n in self.ids}
        senders = {n: topology_senders(n, self.ids, params["topology"]) for n in self.ids}
        out_degree = {n: len(topology_neighbours(n, self.ids, params["topology"])) for n in self.ids}
        payload_bytes = len(serialize_weights(initial, compression))
        batch = int(training["batch_size"])
        total_bytes, minutes, round_log = 0, 0.0, []
        x, y = self.data["x_train"], self.data["y_train"]
        for round_index in range(self.rounds):
            compute = {}
            for index, node in enumerate(self.ids):
                model.set_weights(weights[node])
                for variable, value in zip(optimizer.variables, opt_state[node]):
                    variable.assign(value)
                rows = self.shards[index]
                started = time.perf_counter()
                tf.keras.utils.set_random_seed(self.seed * 1000 + round_index * 997 + index)
                model.fit(x[rows], y[rows], batch_size=batch, epochs=self.epochs, verbose=0, shuffle=True)
                compute[node] = time.perf_counter() - started
                weights[node] = model.get_weights()
                opt_state[node] = [v.numpy() for v in optimizer.variables]
            # Exchange: what a peer receives is the serialized (int8 or float32) model.
            sent = {n: deserialize_weights(serialize_weights(weights[n], compression)) for n in self.ids}
            new = {}
            for index, node in enumerate(self.ids):
                contributions = [Contribution(node, weights[node], len(self.shards[index]), len(senders[node]))]
                for peer in senders[node]:
                    peer_index = self.ids.index(peer)
                    contributions.append(Contribution(peer, sent[peer], len(self.shards[peer_index]), len(senders[peer])))
                new[node] = aggregate(params["aggregation"], contributions)
            weights = new
            round_bytes = payload_bytes * sum(out_degree.values())
            total_bytes += round_bytes
            round_minutes = (max(compute.values()) + round_bytes * 8 / (LINK_MBPS * 1e6)) / 60
            minutes += round_minutes
            round_log.append({"round": round_index + 1, "max_compute_s": round(max(compute.values()), 2),
                              "sum_compute_s": round(sum(compute.values()), 1), "mb": round(round_bytes / 1e6, 2)})
            log(f"  round {round_index + 1}/{self.rounds}: {sum(compute.values()):.0f}s compute, {round_bytes / 1e6:.1f} MB")
        validation = [self._evaluate(model, weights[n], self.data["x_validation"], self.data["y_validation"])[0]
                      for n in self.ids]
        return {"params": params, "compression": compression, "accuracy": float(np.mean(validation)),
                "validation_std": float(np.std(validation)), "comm_mb": total_bytes / 1e6, "minutes": minutes,
                "parameter_count": int(model.count_params()), "rounds": round_log,
                "_weights": weights, "_validation": validation, "_model": model}

    def test(self, trial: dict[str, Any]) -> dict[str, Any]:
        def f1_score(truth: np.ndarray, predicted: np.ndarray, average: str = "macro") -> float:
            scores = []
            for label in np.unique(truth):
                tp = np.sum((predicted == label) & (truth == label))
                fp = np.sum((predicted == label) & (truth != label))
                fn = np.sum((predicted != label) & (truth == label))
                scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
            return float(np.mean(scores))

        model, accs, f1s = trial["_model"], [], []
        for node in self.ids:
            acc, predicted = self._evaluate(model, trial["_weights"][node], self.data["x_test"], self.data["y_test"])
            accs.append(acc)
            f1s.append(float(f1_score(self.data["y_test"], predicted, average="macro")))
        best = int(np.argmax(trial["_validation"]))
        return {"test_accuracy": float(np.mean(accs)), "test_std": float(np.std(accs)),
                "macro_f1": float(np.mean(f1s)), "deployed_node": self.ids[best],
                "deployed_test_accuracy": accs[best], "deployed_macro_f1": f1s[best]}


# ---------------------------------------------------------------- arms

def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    lines: list[str] = []

    def log(text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"{stamp} {text}", flush=True)
        lines.append(f"{stamp} {text}")

    net = VirtualNetwork(args.dataset, args.nodes, args.split, args.seed, args.threads)
    scale_prompts(args.nodes, net.degree)
    sizes = [len(s) for s in net.shards]
    log(f"{args.dataset} {args.split} seed {args.seed}: {args.nodes} virtual nodes, shard sizes {min(sizes)}-{max(sizes)}, "
        f"arm {args.arm}, budget {net.rounds}x{net.epochs}, data {net.data['source']}")
    goal = {"dataset": args.dataset, "dataset_split": args.split, "rounds": net.rounds, "local_epochs": net.epochs,
            "topology": "directed_ring", "aggregation": "fedavg", "sync_mode": "semi_sync", "seed": args.seed}
    baseline_params = {"model": "small", "topology": "directed_ring", "aggregation": "fedavg",
                       "sync_mode": "semi_sync", "lr_factor": 1.0, "batch_size": int(net.base["training"]["batch_size"])}
    trials: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []

    def train(params: dict[str, Any], compression: str, label: str) -> dict[str, Any]:
        log(f"{label}: {json.dumps(params)} ({compression})")
        result = net.train(params, compression, log)
        result["label"] = label
        log(f"{label}: validation {result['accuracy']:.4f}, {result['comm_mb']:.1f} MB, {result['minutes']:.1f} min")
        trials.append(result)
        return result

    train(baseline_params, "none", "baseline")
    compression = "int8" if args.arm in INT8_ARMS else "none"
    try:  # free memory per virtual node on the PC (system site-packages)
        import psutil

        free_mb = int(psutil.virtual_memory().available / 2**20 / args.nodes)
    except ImportError:
        free_mb = None
    cluster = {"workers_ready": args.nodes, "min_free_mb": free_mb}
    budget = CONFIG_TRIALS.get(args.arm, 0)
    if args.arm == "slm_direct":
        model_call = make_model_call()
        legal = slm_direct.space((32, 64), AGGREGATION_RULES, SYNC_MODES, CONFIG_LR_FACTORS)
        defaults = {**baseline_params, "batch_size": 32}
        params_small = trials[0]["parameter_count"]
        params_large = slm_direct.large_parameter_count(net.base)
        for trial in range(budget):
            history = [{"params": t["params"], "accuracy": t["accuracy"], "comm_mb": t["comm_mb"],
                        "minutes": t["minutes"]} for t in trials]
            t0 = time.perf_counter()
            proposal = slm_direct.propose(model_call, goal, history, legal, defaults, params_small, params_large,
                                          lambda topology: net.degree[topology], trial, cluster)
            proposal["latency_s"] = round(time.perf_counter() - t0, 1)
            decisions.append(proposal)
            log(f"decision {trial + 1}: {proposal['why'][:300]}")
            if proposal["finish"]:
                break
            train(proposal["params"], compression, f"trial {trial + 1}")
    elif args.arm == "maestro_llm":
        model_call = make_model_call()
        space = config_space(goal, {})
        defaults = {**MAESTRO_LLM_DEFAULT, "batch_size": space["batch_size"][0]}
        for trial in range(budget):
            history = [({k: v for k, v in t["params"].items() if k != "model"}, t["accuracy"]) for t in trials]
            t0 = time.perf_counter()
            try:
                proposal = maestro_agents.propose(model_call, goal, history, space, defaults, cluster, trial, budget)
            except Exception as error:  # noqa: BLE001
                proposal = {"params": defaults, "why": f"Agents unavailable ({error}): safe default.", "repairs": ["all"]}
            proposal["latency_s"] = round(time.perf_counter() - t0, 1)
            decisions.append(proposal)
            log(f"decision {trial + 1}: {str(proposal.get('why'))[:300]}")
            train({"model": "small", **proposal["params"]}, compression, f"trial {trial + 1}")
    elif args.arm == "topo_complete":
        # The testbed's fixed-structure arm: trial 1 its own configuration, trials 2-3 the testbed's
        # TPE (next_search_config) over learning rate and batch size, the structure fixed.
        topology = LITERATURE_TOPOLOGIES["topo_complete"][0]
        structure = {"topology": topology, "aggregation": "uniform", "sync_mode": "sync"}
        policy_goal = {**goal, "decision_policy": "topo_complete"}
        for trial in range(budget):
            if trial == 0:
                params = {**structure, "lr_factor": 1.0, "batch_size": baseline_params["batch_size"]}
            else:
                state = {"baseline_architecture": net.base, "experiments": [
                    {"step": "baseline_training" if t["label"] == "baseline" else ABLATION_STEP, "status": "completed",
                     "validation_accuracy": t["accuracy"],
                     "search_params": {k: v for k, v in t["params"].items() if k != "model"}} for t in trials]}
                params = next_search_config(policy_goal, state, "topo_complete", trial, fixed=structure)
            decisions.append({"structure_fixed": params})
            train({"model": "small", **params}, compression, f"trial {trial + 1}")
    elif args.arm == "direct_random":
        legal = slm_direct.space((32, 64), AGGREGATION_RULES, SYNC_MODES, CONFIG_LR_FACTORS)
        rng = random.Random(f"direct_random:{args.dataset}:{args.split}:{args.seed}:{args.nodes}")
        seen = {json.dumps(baseline_params, sort_keys=True)}
        for trial in range(budget):
            while True:
                params = {name: rng.choice(values) for name, values in legal.items()}
                if json.dumps(params, sort_keys=True) not in seen:
                    seen.add(json.dumps(params, sort_keys=True))
                    break
            decisions.append({"random": params})
            train(params, compression, f"trial {trial + 1}")

    # Selection on global validation only; the test set is used once, for the selected trial.
    best = max(trials, key=lambda t: t["accuracy"])
    test = net.test(best)
    log(f"selected {best['label']}: validation {best['accuracy']:.4f}, test {test['test_accuracy']:.4f}, "
        f"macro-F1 {test['macro_f1']:.4f}")
    clean = [{k: v for k, v in t.items() if not k.startswith("_")} for t in trials]
    return {
        "study": "scalability-virtual-nodes", "dataset": args.dataset, "split": args.split, "seed": args.seed,
        "nodes": args.nodes, "arm": args.arm, "budget": {"rounds": net.rounds, "local_epochs": net.epochs},
        "link_mbps": LINK_MBPS, "data_source": str(net.data["source"]), "shard_sizes": sizes,
        "degree": net.degree, "trials": clean, "decisions": decisions, "selected": best["label"],
        "best_validation_accuracy": best["accuracy"], **test,
        "comm_mb_total": sum(t["comm_mb"] for t in trials), "minutes_total": sum(t["minutes"] for t in trials),
        "pc_seconds": round(time.time() - started, 1), "log": lines,
    }


# Reported node counts: 8 (simulator check against the testbed), 20 and 100 virtual nodes.
# Set SCALE_ANY_NODES=1 to run any other count.
CAMPAIGN_NODES = (8, 20, 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="mnist", choices=sorted(BUDGETS))
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--arm", default="slm_direct", choices=ARMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="dirichlet_a05")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "scale"))
    args = parser.parse_args()
    if args.dataset in DROPPED_DATASETS:
        print(f"{args.dataset} is not part of the paper (dropped 2026-12-30); skipping", flush=True)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"scale-{args.dataset}-{args.split}-n{args.nodes}-{args.arm}-s{args.seed}.json"
    if target.exists():
        print(f"exists, skipped: {target.name}")
        return
    if args.nodes not in CAMPAIGN_NODES and os.environ.get("SCALE_ANY_NODES") != "1":
        print(f"not in the campaign node counts {CAMPAIGN_NODES}, skipped: {target.name}")
        return
    result = run(args)
    target.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"written {target}")


if __name__ == "__main__":
    main()
