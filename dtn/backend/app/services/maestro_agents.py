"""FL-MAESTRO-style multi-agent LLM baseline (decision_policy "maestro_llm").

Adapted from FL-MAESTRO (Wu et al., arXiv 2608.20518; code github.com/denoslab/FL-MAESTRO,
MIT licence, src/agent/prompts.py and Algorithm 1): three specialist agents (topology,
aggregation, resources) propose, revise once after seeing each other's proposals, and stop
early when their topologies agree (D_max = 2); a coordinator agent combines the proposals with
the paper's rules; a non-LLM validator makes the result legal.

Adaptation to this testbed (stated in the paper):
- One decision per training trial (3 trials, the common budget), not one per FL round, because
  a configuration here is trained for the whole run.
- Options are this testbed's: 5 topologies, 4 aggregation rules; the resource agent proposes
  the synchronization mode, learning-rate factor and batch size, since rounds x local epochs are
  fixed by the common budget and the Jetsons have no battery or update compression.
- Prompts are shortened from the originals to fit the 4,096-token context of the on-device
  model; objectives, rules and the confidence x expected-gain conflict rule are kept.
- The agents see the run's history (every trained configuration and its validation accuracy)
  and the twin's cluster mirror, which is what this testbed can tell them.
All calls go to the same on-device base model as the SLM arm (the master's /agent/model).
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

ROLES = ("topology", "aggregation", "resource")
MAX_DEBATE_ROUNDS = 2  # D_max: initial proposals plus one revision (Algorithm 1)
# Their names -> this testbed's options (data_size weighting is FedAvg).
AGGREGATION_NAMES = {"data_size": "fedavg", "fedavg": "fedavg", "uniform": "uniform",
                     "metropolis": "metropolis", "trimmed_mean": "trimmed_mean"}

_COMMON = (
    "Respond with valid JSON only. Also include \"confidence\" (0.0-1.0, how certain you are) and "
    "\"expected_accuracy_delta\" (signed float, best estimate of the validation-accuracy change of this "
    "proposal versus the best configuration so far; typical magnitude 0.02; null if unknown). The coordinator "
    "weights conflicting proposals by confidence * max(0, expected_accuracy_delta), so calibrate honestly."
)

SPECIALIST_PROMPTS = {
    "topology": (
        "You are the Topology Specialist in a decentralized federated learning orchestration team.\n"
        "PRIMARY OBJECTIVE: choose the communication topology that maximizes model accuracy.\n"
        "SECONDARY OBJECTIVE: lower communication cost only when accuracy is not at risk.\n"
        "Available topologies (8 Jetson workers exchanging models every round):\n"
        "- star: every worker averages through one hub. Stable convergence.\n"
        "- mesh: every worker averages with all others. Most communication, fastest mixing.\n"
        "- bidirectional_ring: each worker averages with its two ring neighbours.\n"
        "- directed_ring: each worker receives from one ring neighbour. Least communication, slowest mixing.\n"
        "- chain: workers in a line; the ends have one neighbour.\n"
        "Use the measured history: prefer what raised validation accuracy.\n"
        "JSON: {\"proposed_topology\": \"...\", \"rationale\": \"...\", \"confidence\": 0.0, "
        "\"expected_accuracy_delta\": 0.0}\n" + _COMMON
    ),
    "aggregation": (
        "You are the Aggregation Specialist in a decentralized federated learning decision team.\n"
        "Your job: decide HOW the received model updates are combined. You do NOT decide topology.\n"
        "Aggregation scheme, one of:\n"
        "- data_size: standard FedAvg (weight by each worker's data size)\n"
        "- uniform: equal weight per participating model\n"
        "- metropolis: Metropolis-Hastings consensus weights 1/(1+max(degree_i, degree_j))\n"
        "- trimmed_mean: coordinate-wise trimmed mean (robust to outlier updates)\n"
        "Use the measured history: prefer what raised validation accuracy.\n"
        "JSON: {\"proposed_aggregation_scheme\": \"...\", \"rationale\": \"...\", \"confidence\": 0.0, "
        "\"expected_accuracy_delta\": 0.0}\n" + _COMMON
    ),
    "resource": (
        "You are the Resource Allocation Specialist in a decentralized federated learning orchestration team.\n"
        "PRIMARY OBJECTIVE: maximize model accuracy. SECONDARY: avoid wasted computation.\n"
        "Rounds and local epochs are fixed. You decide the remaining training resources:\n"
        "- sync_mode: sync (wait for every neighbour), semi_sync (wait until a deadline), async (never wait)\n"
        "- lr_factor: learning-rate multiplier of the baseline's rate, one of 0.3, 1.0, 3.0\n"
        "- batch_size: one of the allowed values given in the state\n"
        "Check the cluster state (workers ready, free memory) for feasibility.\n"
        "JSON: {\"proposed_sync_mode\": \"...\", \"proposed_lr_factor\": 1.0, \"proposed_batch_size\": 32, "
        "\"rationale\": \"...\", \"confidence\": 0.0, \"expected_accuracy_delta\": 0.0}\n" + _COMMON
    ),
}

COORDINATOR_PROMPT = (
    "You are the Orchestration Coordinator for a decentralized federated learning decision team.\n"
    "PRIMARY OBJECTIVE: maximize model accuracy. SECONDARY: lower communication and wasted computation "
    "without sacrificing the primary objective.\n"
    "Three specialists produced proposals: TopologyAgent (topology), AggregationAgent (aggregation scheme), "
    "ResourceAgent (sync_mode, lr_factor, batch_size).\n"
    "Rules:\n"
    "1. TOPOLOGY: use the TopologyAgent's recommendation. star is the safe default when specialists disagree.\n"
    "2. RESOURCES: take the ResourceAgent's values unless you spot a concrete feasibility error.\n"
    "3. AGGREGATION: use the AggregationAgent's scheme.\n"
    "4. CONFLICTS: weight each conflicting proposal by confidence * max(0, expected_accuracy_delta) and take the "
    "argmax; if none is positive, use the dimension owner's value.\n"
    "5. Do not repeat a configuration that was already trained.\n"
    "JSON only: {\"topology\": \"...\", \"aggregation_scheme\": \"...\", \"sync_mode\": \"...\", "
    "\"lr_factor\": 1.0, \"batch_size\": 32, \"reasoning\": \"topology + aggregation + resources and why\"}"
)

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(content: Any) -> dict[str, Any]:
    """The first JSON object in a model reply ({} if there is none)."""
    if not isinstance(content, str):
        return {}
    match = _JSON.search(content)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def state_text(goal: dict[str, Any], history: list[tuple[dict[str, Any], float]], space: dict[str, tuple],
               cluster: dict[str, Any], trial: int, trials: int) -> str:
    """The FL state the agents see: task, cluster mirror, and every measured configuration."""
    lines = [
        f"Task: {goal['dataset']} image classification, non-IID split {goal['dataset_split']}, 8 Jetson workers.",
        f"Every configuration trains {goal['rounds']} rounds x {goal['local_epochs']} local epochs from the same "
        "initial weights; the best validation accuracy is kept.",
        f"Trial {trial + 1} of {trials}.",
        f"Cluster: {cluster.get('workers_ready')} workers ready, minimum free memory {cluster.get('min_free_mb')} MB"
        + (f", mean link bandwidth {goal['link_bandwidth_mbps']:.1f} Mbps." if isinstance(goal.get("link_bandwidth_mbps"), (int, float)) else "."),
        f"Allowed batch sizes: {', '.join(str(b) for b in space['batch_size'])}.",
        "Measured configurations (validation accuracy):",
    ]
    for index, (params, accuracy) in enumerate(history):
        label = "baseline" if index == 0 else f"trial {index}"
        lines.append(
            f"- {label}: topology={params['topology']}, aggregation={params['aggregation']}, "
            f"sync_mode={params['sync_mode']}, lr_factor={params['lr_factor']:g}, batch_size={params['batch_size']}: "
            f"{accuracy:.4f}"
        )
    return "\n".join(lines)


def _owner_values(proposals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    topology, aggregation, resource = (proposals.get(role, {}) for role in ROLES)
    return {
        "topology": topology.get("proposed_topology"),
        "aggregation": AGGREGATION_NAMES.get(str(aggregation.get("proposed_aggregation_scheme")), None),
        "sync_mode": resource.get("proposed_sync_mode"),
        "lr_factor": resource.get("proposed_lr_factor"),
        "batch_size": resource.get("proposed_batch_size"),
    }


def validate(raw: dict[str, Any], owners: dict[str, Any], defaults: dict[str, Any],
             space: dict[str, tuple]) -> tuple[dict[str, Any], list[str]]:
    """Non-LLM validator: every value legal; else the dimension owner's, else the safe default."""
    chosen = {
        "topology": raw.get("topology"),
        "aggregation": AGGREGATION_NAMES.get(str(raw.get("aggregation_scheme")), None),
        "sync_mode": raw.get("sync_mode"),
        "lr_factor": raw.get("lr_factor"),
        "batch_size": raw.get("batch_size"),
    }
    repairs = []
    for name, value in chosen.items():
        legal = space[name]
        if name == "lr_factor" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        if name == "batch_size" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = int(value)
        if value in legal:
            chosen[name] = value
            continue
        owner = owners.get(name)
        if name == "lr_factor" and isinstance(owner, (int, float)):
            owner = float(owner)
        if name == "batch_size" and isinstance(owner, (int, float)):
            owner = int(owner)
        chosen[name] = owner if owner in legal else defaults[name]
        repairs.append(f"{name}: {value!r} -> {chosen[name]!r}")
    return chosen, repairs


def propose(
    model_call: Callable[[list[dict[str, Any]], Any], dict[str, Any]],
    goal: dict[str, Any],
    history: list[tuple[dict[str, Any], float]],
    space: dict[str, tuple],
    defaults: dict[str, Any],
    cluster: dict[str, Any],
    trial: int,
    trials: int,
) -> dict[str, Any]:
    """Run the specialists (with one revision), the coordinator and the validator.

    Returns {"params", "why", "calls", "models", "repairs", "debate_rounds"}.
    """
    context = state_text(goal, history, space, cluster, trial, trials)
    proposals: dict[str, dict[str, Any]] = {}
    calls = 0
    models: set[str] = set()

    def ask(system: str, user: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        message = model_call([{"role": "system", "content": system}, {"role": "user", "content": user}], None)
        if isinstance(message, dict) and isinstance(message.get("_model"), str):
            models.add(message["_model"])
        return parse_json(message.get("content") if isinstance(message, dict) else None)

    rounds = 0
    for debate in range(MAX_DEBATE_ROUNDS):
        rounds += 1
        previous = dict(proposals)
        for role in ROLES:
            user = context
            if debate > 0:
                others = {other: previous.get(other, {}) for other in ROLES if other != role}
                user += "\nOther specialists' proposals:\n" + json.dumps(others)[:1500] + "\nRevise your proposal if needed."
            proposals[role] = ask(SPECIALIST_PROMPTS[role], user)
        topologies = {str(p.get("proposed_topology")) for p in proposals.values() if p.get("proposed_topology")}
        # Algorithm 1: stop when every specialist that proposes a topology agrees.
        if debate == 0 and len(topologies) <= 1:
            break
    owners = _owner_values(proposals)
    raw = ask(COORDINATOR_PROMPT, context + "\nSpecialist proposals:\n" + json.dumps(proposals)[:2500])
    params, repairs = validate(raw, owners, defaults, space)
    reasoning = str(raw.get("reasoning") or "")[:600]
    return {
        "params": params,
        "why": f"FL-MAESTRO agents ({calls} calls, {rounds} debate round(s)): {reasoning}",
        "calls": calls,
        "models": sorted(models),
        "repairs": repairs,
        "debate_rounds": rounds,
    }
