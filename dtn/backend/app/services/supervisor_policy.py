"""Pure decision contract for the DFL supervisor agent.

The supervisor asks the on-device SLM to choose only the *next high-level step* from a
small, stage-filtered tool set. A measured benchmark on the master Jetson showed that
offering all 14 coordinator tools made Qwen3.5-4B pick a read-only status tool every
time, while a compact set of progress steps produced a useful choice every time
(docs/evidence/agent-toolcall-benchmark-2026-11-17.json). Everything the model does not
need to decide (architecture JSON, dataset split, seeds, retries) is filled in by the
coordinator, so a decision is always small and schema-checkable.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

from common.pruning import PASS_THROUGH_LAYERS, PRUNABLE_LAYERS

from app.services import slm_direct

DATASETS = ("mnist", "cifar10", "fashion_mnist", "femnist", "cifar100", "uci_har", "gtsrb")
# 32x32 RGB datasets: extended NAS space (augmentation is set per dataset below).
RGB_DATASETS = ("cifar10", "cifar100", "gtsrb")
# Native (height, width) of each supported dataset (preprocessing must not resize them).
DATASET_IMAGE_SIZES = {
    "mnist": (28, 28),
    "cifar10": (32, 32),
    "fashion_mnist": (28, 28),
    "femnist": (28, 28),
    "cifar100": (32, 32),
    "uci_har": (128, 9),
    "gtsrb": (32, 32),
}
DATASET_SPLITS = ("stratified", "dirichlet_a01", "dirichlet_a03", "dirichlet_a05", "dirichlet_a07", "dirichlet_a09")
TOPOLOGIES = ("directed_ring", "bidirectional_ring", "mesh", "chain", "star", "exponential", "learned")
AGGREGATIONS = ("fedavg", "uniform", "metropolis", "trimmed_mean")
SYNC_MODES = ("sync", "semi_sync", "async")
FINISH_OUTCOMES = ("objective_achieved", "no_worthwhile_action", "blocked")

# Steps that start a measured experiment on the cluster, in the order the
# deterministic fallback policy tries them.
SEARCH_STEPS = ("run_nas", "run_hpo", "learn_topology", "optimize_topology", "optimize_aggregation", "optimize_sync")
EXPERIMENT_STEPS = (
    "baseline_training",
    "run_nas",
    "run_hpo",
    "learn_topology",
    "optimize_topology",
    "optimize_aggregation",
    "optimize_sync",
    "measure_step",
    "train_final",
    "continue_training",
    "prune_model",
    "ablation_training",
)
# Ablation runs (goal["ablation_configs"]): after the baseline, the supervisor trains each
# listed configuration (architecture, topology, aggregation, sync mode) in order with the
# baseline's budget; no search step and no language-model decision is involved.
ABLATION_STEP = "ablation_training"
# Fair, step-by-step evaluation (goal["measure_each_step"]): after each of these steps
# the supervisor trains the configuration found so far with exactly the baseline's
# rounds x epochs from the same initial weights, so every step's effect is measured
# under one training budget. learn_topology already trains with that budget.
MEASURED_STEPS = ("run_nas", "run_hpo", "optimize_topology", "optimize_aggregation", "optimize_sync")
# Steps that need a measured, trained model (and a custom layer architecture).
MODEL_STEPS = ("train_final", "prune_model")
# Measured on MNIST (8 workers): 50% pruning gave 3.9x fewer parameters but lost ~5
# points after a 5-round fine-tune; 30% keeps the model lighter with a smaller loss.
PRUNE_RATIO = 0.3
# A pruned model is accepted when its mean accuracy is within this of the best.
PRUNE_MAX_ACCURACY_DROP = 0.02
PRUNE_MIN_FINE_TUNE_ROUNDS = 5
# A rejected 30% prune is retried once at this gentler ratio.
PRUNE_RETRY_RATIO = 0.15
# The topology sweep trains every candidate topology; a short screening run ranks
# them at a fraction of the cost (5 topologies x 10 rounds took ~55 minutes).
TOPOLOGY_SWEEP_ROUNDS = 4
MAX_STEP_FAILURES = 2
# When every search step is done and the target is still missed, training continues
# from the run's best checkpoint, at most this often and only while it keeps helping.
MAX_CONTINUATIONS = 2
CONTINUATION_MIN_GAIN = 0.005
# A run this close to its target, with this much time left, always continues training.
CONTINUATION_NEAR_TARGET = 0.05
CONTINUATION_MIN_MINUTES = 30

STEP_TOOLS: dict[str, dict[str, Any]] = {
    "run_nas": {
        "description": (
            "Search a better small CNN on every worker's own data and validation split. "
            "Useful when the baseline model may be too small or too large."
        ),
        # The search budget comes from the operator's goal: a model-chosen budget was
        # too small for even two candidates and made every search time out.
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "run_hpo": {
        "description": (
            "Tune the learning rate and batch size of the best architecture so far on every "
            "worker's own data. Useful after NAS, or when training looks unstable or slow."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "prune_model": {
        "description": (
            "Remove the least important 30% of channels of the best trained model and "
            "fine-tune it on all workers. Makes the model smaller and faster on the Jetsons; "
            "useful once accuracy is good enough."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "learn_topology": {
        "description": (
            "Learn a new peer-to-peer topology with APG from measured peer-model losses and "
            "waiting times on the real workers, then train on it. Useful on non-IID data "
            "when peers learn slowly from each other; works for every dataset."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "optimize_topology": {
        "description": (
            "Measure candidate peer-to-peer topologies and select the best one by reward. "
            "Useful when peers learn slowly from each other on non-IID data."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "optimize_aggregation": {
        "description": (
            "Measure the model aggregation rules (fedavg, uniform, metropolis, trimmed_mean) "
            "with the current topology and select the best one by the quality-gated reward. "
            "Useful when workers' models disagree on non-IID data."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "optimize_sync": {
        "description": (
            "Measure the synchronization modes (sync waits for every peer, semi_sync waits up "
            "to a deadline, async uses each peer's newest model without waiting) and select "
            "the best one by the quality-gated reward. Useful when workers wait for slow peers."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    "train_final": {
        "description": (
            "Retrain with the best architecture and topology found so far. Useful after a "
            "search found something better than the baseline configuration."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "rounds": {"type": "integer", "minimum": 1, "maximum": 20},
                "local_epochs": {"type": "integer", "minimum": 1, "maximum": 20},
                "topology": {"enum": list(TOPOLOGIES)},
                "aggregation": {
                    "enum": list(AGGREGATIONS),
                    "description": (
                        "fedavg weights peers by data size; uniform equally; metropolis "
                        "uses consensus weights; trimmed_mean ignores one outlying peer."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    "continue_training": {
        "description": (
            "Continue training the run's best model (its trained weights, architecture and "
            "topology) for more rounds on all workers. Useful when the target is not met yet "
            "and the best model was still improving."
        ),
        "parameters": {
            "type": "object",
            "properties": {"rounds": {"type": "integer", "minimum": 1, "maximum": 20}},
            "additionalProperties": False,
        },
    },
    "finish_workflow": {
        "description": "End the workflow when the target is met or no listed step is worthwhile.",
        "parameters": {
            "type": "object",
            "properties": {
                "outcome": {"enum": list(FINISH_OUTCOMES)},
                "summary": {"type": "string", "minLength": 1, "maxLength": 400},
            },
            "required": ["outcome", "summary"],
            "additionalProperties": False,
        },
    },
}
# Every step accepts an optional one-sentence reason so each decision is explainable even
# when the model returns a tool call without assistant text.
REASON_PROPERTY = {"type": "string", "maxLength": 300}
for _tool in STEP_TOOLS.values():
    _tool["parameters"]["properties"].setdefault("reason", REASON_PROPERTY)
_VALIDATORS = {
    name: Draft202012Validator(tool["parameters"]) for name, tool in STEP_TOOLS.items()
}

SYSTEM_PROMPT = (
    "You are the supervisor agent of a decentralized federated learning (DFL) cluster of "
    "Jetson devices. Choose the single next step by calling exactly one provided tool. "
    "Use only the state JSON as evidence. Prefer the step most likely to raise the mean "
    "worker validation accuracy toward the target within the remaining budget. Call "
    "finish_workflow when no listed step is worthwhile. Put one short sentence explaining "
    "your choice in the tool's reason argument."
)


# Cost-aware SLM agent (goal["cost_aware"], docs/cost-aware-plan.md): the same SLM, tools and
# 7-experiment budget, but the objective names communication and time, the state lists each
# step's estimated cost, the run may finish early, sweeps and the NAS federated check screen
# candidates with fewer rounds, a sweep tie goes to the cheaper candidate, and a change that
# raises the per-round traffic is kept only for a real accuracy gain.
SYSTEM_PROMPT_COST_AWARE = (
    "You are the supervisor agent of a decentralized federated learning (DFL) cluster of "
    "Jetson devices on a shared Wi-Fi network. Choose the single next step by calling exactly "
    "one provided tool. Use only the state JSON as evidence. Aim for the highest mean worker "
    "validation accuracy while spending as little communication (MB sent between workers) and "
    "time as possible: prefer steps with a large expected accuracy gain per MB and per minute; "
    "the state lists each step's estimated cost. Call finish_workflow when the remaining steps "
    "are unlikely to repay their cost. Put one short sentence explaining your choice in the "
    "tool's reason argument."
)
COST_AWARE_SWEEP_ROUNDS = 2
COST_AWARE_NAS_FEDERATED_ROUNDS = 2
# Float32 weights, sent uncompressed in practice (measured: 129.9 KB per send of a
# 32,794-parameter model).
BYTES_PER_PARAMETER = 4.0
# The cost-aware agent's trainings exchange int8 weights (development fix 3): 1 byte per
# parameter plus one scale per tensor. Its topology sweep also measures the static
# exponential graph (log2 n models per round), which the other arms' sweeps do not offer.
COST_AWARE_COMPRESSION = "int8"
COST_AWARE_BYTES_PER_PARAMETER = 1.0
COST_AWARE_SWEEP_TOPOLOGIES = ("directed_ring", "bidirectional_ring", "exponential", "mesh", "chain", "star")


def run_compression(goal: dict[str, Any]) -> dict[str, str]:
    """Peer-exchange encoding parameter of this goal's trainings (absent = float32)."""
    if goal.get("cost_aware") or goal.get("decision_policy") in DIRECT_POLICIES:
        return {"compression": COST_AWARE_COMPRESSION}
    # Control runs: any arm may exchange int8 too (e.g. the complete graph with int8).
    return {"compression": goal["compression"]} if goal.get("compression", "none") != "none" else {}
# Seeded NAS finalists checked on a mesh (master NAS_FEDERATED_FINALISTS + the baseline seed).
NAS_FINALISTS_CHECKED = 3
SWEEP_CANDIDATES = {"optimize_topology": 5, "optimize_aggregation": 4, "optimize_sync": 3}


def mean_out_degree(topology: str | None, workers: int = 8) -> float:
    """Models each worker sends per round on a fixed topology (mean over workers)."""
    n = max(3, int(workers))
    return {
        "directed_ring": 1.0,
        "ring": 1.0,
        "bidirectional_ring": 2.0,
        "chain": 2.0 * (n - 1) / n,
        "star": 2.0 * (n - 1) / n,
        "mesh": float(n - 1),
        "exponential": float(max(1, (n - 1).bit_length())),
    }.get(str(topology), 2.0)


@dataclass(frozen=True)
class Decision:
    step: str
    arguments: dict[str, Any]
    rationale: str
    source: str  # "slm", "slm_repaired", "slm_text", "rule", "fallback", or "policy_<name>"
    model: str | None = None  # the SLM that answered (None for rule and fallback)


class DecisionError(ValueError):
    """The model's reply could not be turned into an allowed, schema-valid step."""


def default_goal(**overrides: Any) -> dict[str, Any]:
    goal = {
        "dataset": "mnist",
        "target_accuracy": 0.95,
        "max_experiments": 6,
        "time_budget_minutes": 480,
        "dataset_split": "dirichlet_a03",
        "rounds": 10,
        "local_epochs": 5,
        "topology": "directed_ring",
        "nas_budget_seconds": 600,
        "seed": 2026,
        "aggregation": "fedavg",
        "sync_mode": "semi_sync",
        "sync_deadline_seconds": 300,
        # Fair, step-by-step evaluation: every training uses rounds x local_epochs from
        # the same initial weights, and each search step is followed by a measurement.
        "measure_each_step": False,
        "cost_aware": False,
    }
    goal.update(overrides)
    return goal


# Training-input augmentation per dataset: flip/shift is the standard CIFAR-10 recipe
# (it lowers local over-fitting on small non-IID shards); a flipped digit is another
# symbol, so MNIST trains on the raw images. A mirrored traffic sign can be another sign
# (keep left / keep right) and a shifted sensor window mixes signals, so GTSRB and UCI HAR
# also train on the raw inputs.
DEFAULT_AUGMENTATION = {
    "mnist": "none",
    "cifar10": "flip_shift",
    "fashion_mnist": "none",
    "femnist": "none",
    "cifar100": "flip_shift",
    "uci_har": "none",
    "gtsrb": "none",
}


# NAS v2 scores candidates on the shared validation split, searches a larger space
# on CIFAR-10, and keeps a design only if it beats the deployed baseline in a short
# federated check; v1 is the former local-objective search (kept for ablations).
NAS_VERSIONS = ("v1", "v2")
NAS_FEDERATED_ROUNDS = 5
NAS_FEDERATED_EPOCHS = 2


def nas_parameters(goal: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """enable_nas parameters for the goal's NAS version."""
    parameters: dict[str, Any] = {
        "enabled": True,
        "dataset_name": goal["dataset"],
        "search_time_limit_seconds": int(goal["nas_budget_seconds"]),
        "seed": int(goal["seed"]),
    }
    if goal.get("nas_version", "v2") == "v1":
        return parameters
    parameters.update(
        objective="federated",
        search_space="extended" if goal["dataset"] in RGB_DATASETS else "compact",
        augmentation=run_augmentation(goal),
        federated_rounds=COST_AWARE_NAS_FEDERATED_ROUNDS if goal.get("cost_aware") else NAS_FEDERATED_ROUNDS,
        federated_epochs=NAS_FEDERATED_EPOCHS,
        **run_compression(goal),
    )
    baseline = state.get("baseline_architecture")
    if is_custom_architecture(baseline):
        parameters["seed_architectures"] = [baseline]
    return parameters


def run_augmentation(goal: dict[str, Any]) -> str:
    """The augmentation every training of this goal uses (goal override, else dataset default)."""
    return goal.get("augmentation") or DEFAULT_AUGMENTATION.get(goal["dataset"], "none")


def new_state() -> dict[str, Any]:
    return {
        "completed_steps": [],
        "experiments": [],
        "best": None,
        "nas_architecture": None,
        "baseline_architecture": None,
        "last_trained_architecture": None,
        "pruning": None,
        "selected_topology": None,
        "selected_aggregation": None,
        "selected_sync_mode": None,
        "trained_configs": [],
        "failures": {},
        "pending_step": None,
        "active": None,
        "best_checkpoint": None,
        "continuations": [],
        "counters": {"slm_decisions": 0, "slm_repairs": 0, "fallback_decisions": 0, "rule_decisions": 0, "policy_decisions": 0},
    }


def experiments_used(state: dict[str, Any]) -> int:
    return sum(1 for item in state.get("experiments", []) if item.get("step") in EXPERIMENT_STEPS)


def config_key(architecture: dict[str, Any] | None, topology: str) -> str:
    architecture_id = "initial"
    if isinstance(architecture, dict):
        architecture_id = str(architecture.get("id") or architecture.get("model_id") or "searched")
    return f"{architecture_id}|{topology}"


def final_training_config(goal: dict[str, Any], state: dict[str, Any], topology: str | None = None) -> str:
    chosen_topology = topology or state.get("selected_topology") or goal["topology"]
    return config_key(state.get("nas_architecture"), chosen_topology)


def allowed_steps(goal: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """Steps the SLM may choose now; finish_workflow is always allowed."""
    completed = set(state.get("completed_steps", []))
    failures = state.get("failures", {})
    steps: list[str] = []
    if experiments_used(state) < int(goal["max_experiments"]):
        if "run_nas" not in completed and failures.get("run_nas", 0) < MAX_STEP_FAILURES:
            steps.append("run_nas")
        if (
            "optimize_topology" not in completed
            and failures.get("optimize_topology", 0) < MAX_STEP_FAILURES
        ):
            steps.append("optimize_topology")
        if "learn_topology" not in completed and failures.get("learn_topology", 0) < MAX_STEP_FAILURES:
            steps.append("learn_topology")
        if (
            "run_hpo" not in completed
            and failures.get("run_hpo", 0) < MAX_STEP_FAILURES
            and is_custom_architecture(tuning_architecture(state))
        ):
            steps.append("run_hpo")
        for sweep in ("optimize_aggregation", "optimize_sync"):
            if sweep not in completed and failures.get(sweep, 0) < MAX_STEP_FAILURES:
                steps.append(sweep)
        if goal.get("cost_aware") and (state.get("selected_topology") or goal["topology"]) == "mesh":
            # On a complete graph every worker averages the same models, so fedavg, uniform
            # and metropolis differ only by data-size weighting: the sweep would pay a full
            # sweep and measurement for (almost) no change. Development fix 2, docs/cost-aware-plan.md.
            steps = [step for step in steps if step != "optimize_aggregation"]
        fair = bool(goal.get("measure_each_step"))
        if fair and experiments_used(state) + 2 > int(goal["max_experiments"]):
            # A measured search step needs one more experiment for its measurement;
            # starting it with one experiment left would overrun the budget.
            steps = [step for step in steps if step not in MEASURED_STEPS]
        has_improvement = bool(state.get("nas_architecture") or state.get("selected_topology"))
        untried = final_training_config(goal, state) not in state.get("trained_configs", [])
        # One explicit final retrain is always worth offering (the SLM may ask for more
        # rounds), even when a search step already trained the same configuration.
        never_retrained = "train_final" not in completed
        # In fair mode every configuration is already measured with the baseline budget;
        # a longer retrain or a continuation would give the agent more training than
        # the baseline it is compared with.
        if not fair and has_improvement and (untried or never_retrained) and failures.get("train_final", 0) < MAX_STEP_FAILURES:
            steps.append("train_final")
        # Compress only a good model: when the target is met, or nothing else can help.
        best = (state.get("best") or {}).get("validation_accuracy")
        target_met = isinstance(best, (int, float)) and best >= float(goal["target_accuracy"])
        if not fair and not target_met and not steps and can_continue(state):
            steps.append("continue_training")
        if can_prune(state) and (target_met or not steps):
            steps.append("prune_model")
        # Fair mode is an ablation: every search step is measured, in the order the SLM
        # chooses, before the run may finish (unless the target is already met). The
        # cost-aware agent may finish early: skipping a step is how it saves cost.
        if fair and not target_met and not goal.get("cost_aware") and any(step in SEARCH_STEPS for step in steps):
            return steps
    steps.append("finish_workflow")
    return steps


def can_continue(state: dict[str, Any]) -> bool:
    """Continue from the best checkpoint while each continuation still improved the run."""
    checkpoint = state.get("best_checkpoint")
    if not isinstance(checkpoint, dict) or not is_custom_architecture(checkpoint.get("architecture")):
        return False
    # A pruned model is the run's deliberate compact result; never retrain past it.
    if "prune_model" in state.get("completed_steps", []):
        return False
    if state.get("failures", {}).get("continue_training", 0) >= MAX_STEP_FAILURES:
        return False
    continuations = state.get("continuations") or []
    if len(continuations) >= MAX_CONTINUATIONS:
        return False
    return not continuations or bool(continuations[-1].get("improved"))


def tuning_architecture(state: dict[str, Any]) -> dict[str, Any] | None:
    """The architecture HPO tunes: the NAS result if any, else the deployed baseline."""
    return state.get("nas_architecture") or state.get("baseline_architecture")


def is_custom_architecture(architecture: Any) -> bool:
    return isinstance(architecture, dict) and architecture.get("model_type") == "custom"


def can_prune(state: dict[str, Any]) -> bool:
    """Prune once, after a completed training, if the trained model is a prunable CNN."""
    completed = set(state.get("completed_steps", []))
    if "prune_model" in completed or state.get("failures", {}).get("prune_model", 0) >= MAX_STEP_FAILURES:
        return False
    trained = [item for item in state.get("experiments", []) if item.get("kind") == "decentralized" and item.get("status") == "completed"]
    if not trained:
        return False
    # Workers keep only their newest model, so pruning compresses the newest training;
    # only do that when it is the best model of the run or within the accepted drop.
    best = state.get("best") or {}
    if best.get("group_id") is not None and trained[-1].get("group_id") != best["group_id"]:
        newest_accuracy = trained[-1].get("validation_accuracy")
        best_accuracy = best.get("validation_accuracy")
        if not (
            isinstance(newest_accuracy, (int, float))
            and isinstance(best_accuracy, (int, float))
            and newest_accuracy >= best_accuracy - PRUNE_MAX_ACCURACY_DROP
        ):
            return False
    # The newest training is what workers hold; only plain CNN/MLP layers can be pruned.
    architecture = state.get("last_trained_architecture")
    if not is_custom_architecture(architecture):
        return False
    layer_types = {layer.get("type") for layer in architecture.get("layers", []) if isinstance(layer, dict)}
    return bool(layer_types) and layer_types <= PRUNABLE_LAYERS | PASS_THROUGH_LAYERS


# The sweeps (topology, aggregation, sync) select the candidate with the highest mean worker
# validation accuracy, the run's objective. They used to select by the multi-objective
# reward, whose bandwidth and waiting terms favour sparse graphs: in 5 of 5 sweeps of the
# MNIST runs of 2026-12-08 that chose a less accurate candidate (chain 0.980 over mesh 0.987).
SWEEP_DESCRIPTIONS = {
    "optimize_topology": (
        "Measure candidate peer-to-peer topologies (directed_ring, bidirectional_ring, mesh, "
        "chain, star) and select the one with the highest accuracy on the shared global validation split. "
        "Useful when peers learn slowly from each other on non-IID data."
    ),
    "optimize_aggregation": (
        "Measure the model aggregation rules (fedavg, uniform, metropolis, trimmed_mean) "
        "with the current topology and select the one with the highest accuracy on the "
        "shared global validation split. Useful when workers' models disagree on non-IID data."
    ),
    "optimize_sync": (
        "Measure the synchronization modes (sync, semi_sync, async) and select the one with "
        "the highest accuracy on the shared global validation split. Useful when workers wait for slow peers."
    ),
}
for _name, _description in SWEEP_DESCRIPTIONS.items():
    STEP_TOOLS[_name]["description"] = _description


def tool_definitions(steps: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": STEP_TOOLS[name]["description"],
                "parameters": STEP_TOOLS[name]["parameters"],
            },
        }
        for name in steps
    ]


def _coerce_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as error:
            raise DecisionError("Tool arguments are not valid JSON") from error
    if not isinstance(raw, dict):
        raise DecisionError("Tool arguments must be a JSON object")
    coerced: dict[str, Any] = {}
    for key, value in raw.items():
        # Small models sometimes quote integers ("5"); accept exact integer strings only.
        if isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,9}", value.strip()):
            coerced[key] = int(value)
        else:
            coerced[key] = value
    return coerced


def _clamp_integers(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Clamp out-of-range integers to the tool bounds (e.g. rounds 50 -> 20).

    A small model asking for "more rounds than allowed" means "as many as allowed";
    rejecting it wasted the repair attempt and ended runs early.
    """
    properties = STEP_TOOLS.get(name, {}).get("parameters", {}).get("properties", {})
    # Drop arguments the tool does not declare (e.g. a stale budget_seconds habit).
    clamped = {key: value for key, value in arguments.items() if key in properties or key == "reason"}
    if isinstance(clamped.get("reason"), str):
        # A long explanation is still a valid decision; keep it, shortened.
        clamped["reason"] = " ".join(clamped["reason"].split())[: REASON_PROPERTY["maxLength"]]
    for key, value in list(clamped.items()):
        schema = properties.get(key)
        if not isinstance(schema, dict) or schema.get("type") != "integer":
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if "minimum" in schema:
            value = max(int(schema["minimum"]), value)
        if "maximum" in schema:
            value = min(int(schema["maximum"]), value)
        clamped[key] = value
    return clamped


def validate_step(name: Any, arguments: Any, allowed: list[str]) -> dict[str, Any]:
    if not isinstance(name, str) or name not in allowed:
        raise DecisionError(f"Step {name!r} is not one of the allowed steps: {', '.join(allowed)}")
    parsed = _clamp_integers(name, _coerce_arguments(arguments))
    try:
        _VALIDATORS[name].validate(parsed)
    except ValidationError as error:
        location = ".".join(str(part) for part in error.absolute_path) or "arguments"
        raise DecisionError(f"Invalid {name} arguments at {location}: {error.message}") from error
    return parsed


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _text_tool_call(content: str) -> tuple[str, Any] | None:
    """Recover a tool call the model wrote as text instead of a native tool call."""
    match = _JSON_OBJECT.search(content)
    if match is None:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("function"), dict):
        value = value["function"]
    name = value.get("name")
    if not isinstance(name, str):
        return None
    return name, value.get("arguments", value.get("parameters", {}))


def _rationale(content: Any) -> str:
    if not isinstance(content, str):
        return ""
    text = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL)
    text = _JSON_OBJECT.sub("", text)
    return " ".join(text.split())[:500]


def _pop_reason(arguments: dict[str, Any], content: str) -> str:
    reason = arguments.pop("reason", None)
    if isinstance(reason, str) and reason.strip():
        return " ".join(reason.split())[:300]
    return _rationale(content)


def parse_decision(message: dict[str, Any], allowed: list[str]) -> Decision:
    """Turn one model message into an allowed, validated step or raise DecisionError."""
    if not isinstance(message, dict):
        raise DecisionError("The model returned no message")
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        first = calls[0] if isinstance(calls[0], dict) else {}
        function = first.get("function") if isinstance(first.get("function"), dict) else {}
        arguments = validate_step(function.get("name"), function.get("arguments"), allowed)
        return Decision(function["name"], arguments, _pop_reason(arguments, content), "slm")
    recovered = _text_tool_call(content)
    if recovered is None:
        raise DecisionError("The model replied in prose without calling one of the allowed tools")
    arguments = validate_step(recovered[0], recovered[1], allowed)
    return Decision(recovered[0], arguments, _pop_reason(arguments, content), "slm_text")


def ablation_decision(goal: dict[str, Any], state: dict[str, Any], minutes_left: float) -> Decision:
    """Next listed ablation configuration, or finish when every one is measured."""
    configs = goal["ablation_configs"]
    done = sum(
        1 for item in state.get("experiments", [])
        if item.get("step") == ABLATION_STEP and item.get("status") == "completed"
    )
    if done < len(configs) and minutes_left > 0:
        config = configs[done]
        return Decision(ABLATION_STEP, {**config, "index": done}, f"Ablation configuration {done + 1}/{len(configs)}: {config['label']}.", "rule")
    summary = f"{done} of {len(configs)} ablation configurations measured."
    return Decision(
        "finish_workflow",
        {"outcome": "no_worthwhile_action" if done == len(configs) else "blocked", "summary": summary},
        "The ablation list is done." if done == len(configs) else "No time budget remains.",
        "rule",
    )


def rule_decision(goal: dict[str, Any], state: dict[str, Any], minutes_left: float) -> Decision | None:
    """Deterministic stop rules that never need the language model."""
    if goal.get("ablation_configs"):
        return ablation_decision(goal, state, minutes_left)
    if goal.get("decision_policy") in CONFIG_POLICIES:
        # Literature baselines: no target, prune or continuation rule; only their own trials.
        return config_policy_decision(goal, state, minutes_left)
    best = state.get("best") or {}
    accuracy = best.get("validation_accuracy")
    target_met = isinstance(accuracy, (int, float)) and accuracy >= float(goal["target_accuracy"])
    slm_arm = goal.get("decision_policy", "slm") == "slm"
    if target_met and minutes_left > 0 and slm_arm and "prune_model" in allowed_steps(goal, state):
        return Decision(
            "prune_model",
            {},
            "The target is met; compress the model for the Jetsons before finishing.",
            "rule",
        )
    if target_met:
        return Decision(
            "finish_workflow",
            {
                "outcome": "objective_achieved",
                "summary": (
                    f"Mean worker validation accuracy {accuracy:.4f} meets the target "
                    f"{float(goal['target_accuracy']):.4f}."
                ),
            },
            "The measured result meets the goal.",
            "rule",
        )
    if minutes_left <= 0:
        return Decision(
            "finish_workflow",
            {"outcome": "blocked", "summary": "The workflow time budget is exhausted."},
            "No time budget remains.",
            "rule",
        )
    gap = float(goal["target_accuracy"]) - accuracy if isinstance(accuracy, (int, float)) else None
    if (
        gap is not None
        and gap <= CONTINUATION_NEAR_TARGET
        and minutes_left >= CONTINUATION_MIN_MINUTES
        and "continue_training" in allowed_steps(goal, state)
    ):
        # Close to the target with budget left: stopping would waste a likely win.
        return Decision(
            "continue_training",
            {},
            (
                f"Best validation accuracy {accuracy:.4f} is {gap * 100:.2f} points below the target "
                f"{float(goal['target_accuracy']):.4f}; continue from the best checkpoint."
            ),
            "rule",
        )
    if allowed_steps(goal, state) == ["finish_workflow"]:
        return Decision(
            "finish_workflow",
            {
                "outcome": "no_worthwhile_action",
                "summary": "Every available improvement step is done, failed twice, or out of budget.",
            },
            "No further step is available.",
            "rule",
        )
    return None


def fallback_decision(goal: dict[str, Any], state: dict[str, Any]) -> Decision:
    """Used when the SLM is unreachable or keeps returning invalid steps."""
    allowed = allowed_steps(goal, state)
    for step in (
        "run_nas", "run_hpo", "learn_topology", "optimize_topology", "optimize_aggregation",
        "optimize_sync", "train_final", "continue_training", "prune_model",
    ):
        if step in allowed:
            return Decision(
                step,
                {},
                "Default improvement order: NAS, HPO, learned topology, topology, aggregation and sync sweeps, retrain, continue, prune.",
                "fallback",
            )
    return Decision(
        "finish_workflow",
        {"outcome": "no_worthwhile_action", "summary": "No improvement step remains."},
        "No improvement step remains.",
        "fallback",
    )


# Baseline decision policies (goal["decision_policy"]) that replace the SLM for comparison.
# They choose among the same search steps the SLM may choose, under the same budget and
# accept rule. In fair mode they never prune: no SLM run under the 7-experiment cap pruned,
# and a pruned deployed model would change the compared accuracy for one arm only.
DECISION_POLICIES = ("slm", "fixed", "random", "rules", "greedy", "maestro_rules", "bo_tpe", "config_random",
                     "topo_ring", "topo_complete", "hyperband", "maestro_llm", "fedprox", "slm_direct",
                     "direct_random", "direct_fixed", "slm_direct_notwin", "direct_tpe")
# Fixed sequence: the supervisor's own built-in default order (fallback_decision), so the
# baseline is the system without any decision-making, not an order chosen for this study.
FIXED_ORDER = ("run_nas", "run_hpo", "learn_topology", "optimize_topology", "optimize_aggregation", "optimize_sync")
# Expert rules, fixed before the baseline campaign (docs/baselines-plan.md):
# * Under non-IID data, decentralized SGD is slowed by the consensus distance between peers,
#   which the communication topology controls (Koloskova et al., ICML 2020; Kong et al.,
#   ICML 2021): start with the communication family; under IID data start with the model.
# * Feedback: keep working on the family (communication or model) whose last measured step
#   gained at least RULES_MIN_GAIN; otherwise switch to the other family.
# RULES_MIN_GAIN is a design parameter, not from the literature: one point is about twice the
# 0.5-point accept tolerance, so only a gain clearly above run-to-run noise counts as
# evidence that the family helps (a +0.3 step is kept, but not taken as a reason to stay).
COMMUNICATION_STEPS = ("optimize_topology", "optimize_aggregation", "optimize_sync", "learn_topology")
MODEL_STEPS_ORDER = ("run_nas", "run_hpo")
RULES_MIN_GAIN = 0.01
TRAINING_STEPS = ("baseline_training", "measure_step", "learn_topology", "train_final", "continue_training")
# Empirical greedy: run the steps in decreasing mean measured gain (points) per split, the
# same priors the fine-tuning teacher used (finetune/slm-supervisor/priors.json), so this arm
# has the information the fine-tuned SLM was trained on, without a language model.
GREEDY_PRIORS = {
    "dirichlet_a01": {"optimize_topology": 24.519, "run_nas": 5.998, "optimize_aggregation": 0.679,
                      "optimize_sync": -0.820, "run_hpo": -1.158, "learn_topology": -12.636},
    "dirichlet_a05": {"optimize_topology": 6.124, "run_nas": 3.354, "optimize_aggregation": -0.009,
                      "optimize_sync": -0.295, "run_hpo": -0.317, "learn_topology": -1.800},
    "dirichlet_a09": {"optimize_topology": 3.554, "run_nas": 2.279, "optimize_aggregation": 0.183,
                      "optimize_sync": 0.014, "run_hpo": -0.277, "learn_topology": -0.728},
}


def _policy_finish(source: str) -> Decision:
    return Decision(
        "finish_workflow",
        {"outcome": "no_worthwhile_action", "summary": "No search step remains."},
        "No search step remains.",
        source,
    )


def policy_choices(goal: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """Search steps a baseline policy may pick now (never finish or prune while one remains)."""
    return [step for step in allowed_steps(goal, state) if step in SEARCH_STEPS]


def policy_seed(goal: dict[str, Any], index: int) -> int:
    """Stable seed per (dataset, split, seed, step index): every dataset gets its own draw."""
    key = f"{goal.get('dataset')}|{goal.get('dataset_split')}|{goal.get('seed')}|{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def last_measured_gain(state: dict[str, Any]) -> tuple[str | None, float | None]:
    """(step, gain) of the latest search step: its measured accuracy minus the best before it.

    (None, None) when there is no search step yet, or when the latest one has no measured
    accuracy (its measurement failed), so the rules never act on an older step's gain."""
    best = None
    last: tuple[str | None, float | None] = (None, None)
    pending: str | None = None
    for item in state.get("experiments", []):
        step = item.get("step")
        accuracy = item.get("validation_accuracy")
        measures = item.get("measures") if step == "measure_step" else ("learn_topology" if step == "learn_topology" else None)
        if step in SEARCH_STEPS and step != "learn_topology":
            pending, last = step, (None, None)  # a new search step: its own measurement decides
        if step not in TRAINING_STEPS:
            continue
        if measures:
            if isinstance(accuracy, (int, float)) and best is not None:
                last = (measures, float(accuracy) - best)
            else:
                last = (None, None)
            pending = None
        if isinstance(accuracy, (int, float)):
            best = float(accuracy) if best is None else max(best, float(accuracy))
    return (None, None) if pending else last


def policy_decision(goal: dict[str, Any], state: dict[str, Any]) -> Decision:
    """Next step chosen by the goal's non-SLM baseline policy."""
    policy = goal.get("decision_policy", "slm")
    choices = policy_choices(goal, state)
    source = f"policy_{policy}"
    if not choices:
        return _policy_finish(source)
    if policy == "fixed":
        step = next(s for s in (*FIXED_ORDER, *choices) if s in choices)
        return Decision(step, {}, f"Fixed sequence (system default order): {', '.join(FIXED_ORDER)}.", source)
    if policy == "random":
        rng = random.Random(policy_seed(goal, len(state.get("completed_steps", []))))
        step = rng.choice(sorted(choices))
        return Decision(step, {}, f"Uniform random choice among {len(choices)} allowed search steps.", source)
    if policy == "greedy":
        priors = GREEDY_PRIORS.get(str(goal.get("dataset_split")), GREEDY_PRIORS["dirichlet_a05"])
        step = max(choices, key=lambda c: (priors.get(c, float("-inf")), -SEARCH_STEPS.index(c)))
        return Decision(step, {}, f"Greedy by mean measured gain: {step} ({priors.get(step, 0):+.2f} points).", source)
    if policy == "rules":
        non_iid = str(goal.get("dataset_split", "")).startswith("dirichlet")
        last_step, gain = last_measured_gain(state)
        if last_step is None:
            family, why = (COMMUNICATION_STEPS, "non-IID data: peer consensus first") if non_iid else (
                MODEL_STEPS_ORDER, "IID data: model first")
        else:
            last_family = COMMUNICATION_STEPS if last_step in COMMUNICATION_STEPS else MODEL_STEPS_ORDER
            other = MODEL_STEPS_ORDER if last_family is COMMUNICATION_STEPS else COMMUNICATION_STEPS
            helped = gain is not None and gain >= RULES_MIN_GAIN
            family = last_family if helped else other
            why = (f"{last_step} gained {gain * 100:+.2f} points: "
                   + ("stay in this family" if helped else "switch family"))
        step = next((s for s in (*family, *COMMUNICATION_STEPS, *MODEL_STEPS_ORDER) if s in choices), choices[0])
        return Decision(step, {}, f"Rule: {why}.", source)
    raise ValueError(f"unknown decision policy: {policy}")


# ---------------------------------------------------------------------------------------
# Literature baselines that choose a whole configuration instead of a search step.
# Each trains its configurations with ABLATION_STEP: the baseline's rounds x local epochs
# from the same installed initial weights, like every measured step of the SLM arm. The
# search arms use the same 4 full trainings as a 7-experiment SLM run (the baseline + 3
# measured steps), and a run's model is chosen by validation accuracy, as for the SLM arm.
# Fixed before any of their runs (docs/baselines-plan.md, "Literature baselines").
# ---------------------------------------------------------------------------------------
CONFIG_POLICIES = ("maestro_rules", "bo_tpe", "config_random", "topo_ring", "topo_complete", "hyperband", "maestro_llm",
                   "fedprox", "slm_direct", "direct_random", "direct_fixed", "slm_direct_notwin", "direct_tpe")
# Every arm gets the same budget: the baseline plus 3 full trainings. A fixed-structure method
# (FL-MAESTRO rules, the literature topologies) trains its own configuration first, then uses
# the other 2 trainings to tune the learning rate and batch size over the same HPO grid with
# TPE, its structure fixed: baselines get the same tuning budget as the searched arms.
CONFIG_TRIALS = {"maestro_rules": 3, "bo_tpe": 3, "config_random": 3, "topo_ring": 3, "topo_complete": 3, "maestro_llm": 3,
                 "fedprox": 3, "slm_direct": 3, "direct_random": 2, "direct_fixed": 1, "slm_direct_notwin": 3,
                 "direct_tpe": 3}
# Decision-maker ablation of the SLM Agent (docs/ablation-adaptability-plan.md, rev 2): the same
# configuration space, int8 exchange and selection, with the SLM replaced by
# * direct_random: a seeded uniform draw from the SLM Agent's space, 2 trials (the SLM Agent
#   trained 2 in each of its 9 runs), never repeating a trained configuration;
# * direct_fixed: one trial of the SLM Agent's most frequent first choice, without feedback.
DIRECT_FIXED_CONFIG = {"model": "large", "topology": "mesh", "aggregation": "fedavg", "sync_mode": "semi_sync",
                       "lr_factor": 1.0, "batch_size": 64}
# * direct_tpe (plan part N, equal menu): TPE over the SLM Agent's whole space, large model included,
#   3 trials as every literature arm.
DIRECT_POLICIES = ("slm_direct", "direct_random", "direct_fixed", "slm_direct_notwin", "direct_tpe")
# The SLM Agent and its digital-twin ablation (plan part M: no measured results, no cluster state).
SLM_DIRECT_POLICIES = ("slm_direct", "slm_direct_notwin")
# FedProx (Li et al., MLSys 2020): the baseline's topology, aggregation and sync with a proximal
# term in local training. Trial 1 uses mu = 0.01 (FL-MAESTRO's setting); trials 2-3 tune mu over
# the FedProx paper's grid with the learning rate and batch size, by TPE.
FEDPROX_FIRST_MU = 0.01
FEDPROX_MUS = (0.001, 0.01, 0.1, 1.0)
# FL-MAESTRO's multi-agent LLM method on the same on-device model (services/maestro_agents.py).
# Its safe default (their coordinator: "STAR is the safe default") when the model is unreachable.
MAESTRO_LLM_DEFAULT = {"topology": "star", "aggregation": "fedavg", "sync_mode": "sync", "lr_factor": 1.0}
FIXED_STRUCTURE_POLICIES = ("maestro_rules", "topo_ring", "topo_complete")
# Fixed topologies of the decentralized-SGD literature: the ring and the complete graph with
# uniform mixing weights (1/3 on a ring), synchronous rounds (Koloskova et al., ICML 2020;
# Kong et al., ICML 2021). On this testbed: bidirectional ring and mesh, "uniform" aggregation.
LITERATURE_TOPOLOGIES = {
    "topo_ring": ("bidirectional_ring", "Koloskova et al. 2020; Kong et al. 2021: ring, uniform 1/3 mixing"),
    "topo_complete": ("mesh", "Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing"),
}
# Hyperband (Li et al., JMLR 2017): with the budget of 3 full trainings only its most
# aggressive bracket fits, which is successive halving (Jamieson and Talwalkar, AISTATS 2016)
# with eta = 3: 6 random configurations at ceil(R/9) rounds, the best 2 at ceil(R/3) rounds,
# the best 1 at the full R rounds. Total rounds <= 3R for every dataset budget (tested).
# Low-fidelity trials are never selected as the run's model (evidence_runs.fair_final).
HYPERBAND_RUNGS = ((6, 9), (2, 3), (1, 1))  # (configurations, R divisor)
CONFIG_MAX_FAILURES = 2
# FL-MAESTRO (Wu et al., arXiv 2608.20518; code github.com/denoslab/FL-MAESTRO, MIT),
# src/baselines/rule_based.py, RuleBasedJoint: hierarchical if a client can aggregate and the
# mean bandwidth is < 5 Mbps, ring if < 3 Mbps, otherwise star; local epochs 2 / 4 / 5 for
# battery < 0.3 / < 0.6 / otherwise; all clients take part; data-size weighting.
MAESTRO_HIER_MBPS = 5.0
MAESTRO_RING_MBPS = 3.0
# Mapping to this testbed (stated in the paper):
# * Jetsons run on mains power: battery = 1.0, so RuleBasedJoint keeps the run's local epochs
#   (its full-battery value), and every Jetson can aggregate.
# * Their "hierarchical" with one aggregator and every other client as its child
#   (aggregator_assignments) is a star around that aggregator here.
# * Their ring averages sequentially along one order: the directed ring here.
# * Data-size weighting is FedAvg; their rounds are synchronous.
MAESTRO_TOPOLOGY = {"star": "star", "hierarchical": "star", "ring": "directed_ring"}
# Configuration space of bo_tpe and config_random: the values the SLM arm's own sweeps and
# HPO grid can reach (common/hpo.py), except NAS architectures and the learned topology,
# which need their own search procedures.
CONFIG_TOPOLOGIES = ("directed_ring", "bidirectional_ring", "mesh", "chain", "star")
CONFIG_LR_FACTORS = (0.3, 1.0, 3.0)
CONFIG_BATCH_SIZES = (32, 64)
CONFIG_PARAMS = ("topology", "aggregation", "sync_mode", "lr_factor", "batch_size")
# TPE: Optuna's TPESampler (Bergstra et al., NeurIPS 2011) with the baseline as its one
# start-up observation, so all 3 trials are model-guided.
TPE_STARTUP_TRIALS = 1
CONFIG_MAX_DRAWS = 200
# common/model_design.py defaults, for a design without training settings
DEFAULT_LEARNING_RATE = 0.001


def maestro_rule_topology(mean_bandwidth_mbps: float, can_aggregate: bool = True) -> str:
    """RuleBasedJoint._pick_topology, same logic (their topology names)."""
    if can_aggregate and mean_bandwidth_mbps < MAESTRO_HIER_MBPS:
        return "hierarchical"
    if mean_bandwidth_mbps < MAESTRO_RING_MBPS:
        return "ring"
    return "star"


def maestro_rule_epochs(battery: float, local_epochs: int) -> int:
    """RuleBasedJoint's battery tiers; their full-battery value is the run's local epochs."""
    if battery < 0.3:
        return 2
    if battery < 0.6:
        return 4
    return local_epochs


def resource_aware_config(battery: float, mean_bandwidth_mbps: float, local_epochs: int) -> dict[str, Any]:
    """FL-MAESTRO ResourceAware (src/baselines/resource_aware.py) on this testbed.

    Theirs: star, epochs = clamp(int(battery * 10), 1, 20), compression = clamp(bw / 10, 0.1, 1).
    Epochs are capped at the run's local epochs so it keeps the common training budget. This
    testbed has no update compression, so the port is exact only when compression is 1.0
    (bandwidth >= 10 Mbps); it then equals RuleBasedJoint's star and is not run separately.
    """
    epochs = max(1, min(20, int(battery * 10)))
    return {
        "topology": "star",
        "local_epochs": min(epochs, local_epochs),
        "compression": max(0.1, min(1.0, mean_bandwidth_mbps / 10.0)),
    }


def _baseline_batch(state: dict[str, Any]) -> int:
    return int(((state.get("baseline_architecture") or {}).get("training") or {}).get("batch_size", 32))


def _config_architecture(base: dict[str, Any], lr_factor: float, batch_size: int, proximal_mu: float = 0.0) -> dict[str, Any]:
    """The baseline architecture with the training settings the HPO grid would give it."""
    from common.hpo import MAX_LEARNING_RATE, MIN_LEARNING_RATE

    architecture = json.loads(json.dumps(base))
    training = dict(architecture.get("training") or {})
    rate = round(min(MAX_LEARNING_RATE, max(MIN_LEARNING_RATE, float(training.get("learning_rate", DEFAULT_LEARNING_RATE)) * lr_factor)), 8)
    training.update(learning_rate=rate, batch_size=int(batch_size))
    training.pop("proximal_mu", None)
    if proximal_mu:
        training["proximal_mu"] = float(proximal_mu)
    architecture["training"] = training
    architecture["id"] = f"{base.get('id', 'baseline')}-lr{lr_factor:g}x-bs{int(batch_size)}" + (
        f"-prox{proximal_mu:g}" if proximal_mu else "")
    return architecture


def config_space(goal: dict[str, Any], state: dict[str, Any]) -> dict[str, tuple]:
    # CIFAR-10/100 on an 8 GB Jetson keep their deployed batch size, as in the HPO grid.
    batches = (_baseline_batch(state),) if goal.get("dataset") in RGB_DATASETS else CONFIG_BATCH_SIZES
    return {
        "topology": CONFIG_TOPOLOGIES,
        "aggregation": AGGREGATIONS,
        "sync_mode": SYNC_MODES,
        "lr_factor": CONFIG_LR_FACTORS,
        "batch_size": batches,
    }


def direct_history(goal: dict[str, Any], state: dict[str, Any]) -> list[dict[str, Any]]:
    """What the direct SLM Agent sees: every measured configuration, its accuracy, data and minutes."""
    history = []
    for item in state.get("experiments", []):
        accuracy = item.get("validation_accuracy")
        if not isinstance(accuracy, (int, float)) or item.get("status", "completed") != "completed":
            continue
        if item.get("step") == "baseline_training":
            params = {"model": "small", "topology": goal["topology"], "aggregation": goal["aggregation"],
                      "sync_mode": goal["sync_mode"], "lr_factor": 1.0, "batch_size": _baseline_batch(state)}
        elif item.get("step") == ABLATION_STEP and isinstance(item.get("search_params"), dict):
            params = {"model": "small", **item["search_params"]}
        else:
            continue
        history.append({"params": params, "accuracy": float(accuracy), "comm_mb": item.get("comm_mb"),
                        "minutes": _experiment_minutes(item)})
    return history


def direct_random_config(goal: dict[str, Any], state: dict[str, Any], trial: int) -> dict[str, Any]:
    """Seeded uniform draw from the SLM Agent's space; redrawn until it differs from every trained one."""
    space = direct_space(goal, state)
    trained = {tuple(sorted(h["params"].items())) for h in direct_history(goal, state)}
    rng = random.Random(policy_seed(goal, 2000 + trial))
    for _ in range(1000):
        params = {name: rng.choice(list(values)) for name, values in space.items()}
        if tuple(sorted(params.items())) not in trained:
            return params
    raise ValueError("no untrained configuration left in the SLM Agent's space")


def direct_tpe_config(goal: dict[str, Any], state: dict[str, Any], trial: int) -> dict[str, Any]:
    """TPE (as bo_tpe) over the SLM Agent's whole space, the model included; never a trained configuration.

    Rebuilt from the run's history at every decision, so it is deterministic for (goal, history, trial).
    """
    import optuna
    from optuna.distributions import CategoricalDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = direct_space(goal, state)
    distributions = {name: CategoricalDistribution(list(values)) for name, values in space.items()}
    sampler = optuna.samplers.TPESampler(seed=policy_seed(goal, 3000 + trial) % (2**32),
                                         n_startup_trials=TPE_STARTUP_TRIALS, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    known: dict[tuple, float] = {}
    for item in direct_history(goal, state):
        params = item["params"]
        if any(params.get(name) not in values for name, values in space.items()):
            continue
        params = {name: params[name] for name in space}
        study.add_trial(optuna.trial.create_trial(params=params, distributions=distributions, value=item["accuracy"]))
        known.setdefault(tuple(params[n] for n in space), item["accuracy"])
    for _ in range(CONFIG_MAX_DRAWS):
        proposal = study.ask(distributions)
        params = dict(proposal.params)
        key = tuple(params[n] for n in space)
        if key not in known:
            return params
        study.tell(proposal, known[key])
    raise RuntimeError("no untried configuration found")


def direct_space(goal: dict[str, Any], state: dict[str, Any]) -> dict[str, tuple]:
    space = config_space(goal, state)
    return slm_direct.space(space["batch_size"], AGGREGATIONS, SYNC_MODES, CONFIG_LR_FACTORS)


def config_history(goal: dict[str, Any], state: dict[str, Any]) -> list[tuple[dict[str, Any], float]]:
    """(configuration, validation accuracy) of the baseline and of every finished trial."""
    history = []
    for item in state.get("experiments", []):
        accuracy = item.get("validation_accuracy")
        if not isinstance(accuracy, (int, float)) or item.get("status", "completed") != "completed":
            continue
        if item.get("step") == "baseline_training":
            params = {"topology": goal["topology"], "aggregation": goal["aggregation"], "sync_mode": goal["sync_mode"],
                      "lr_factor": 1.0, "batch_size": _baseline_batch(state)}
            history.append((params, float(accuracy)))
        elif item.get("step") == ABLATION_STEP and isinstance(item.get("search_params"), dict):
            history.append((dict(item["search_params"]), float(accuracy)))
    return history


def next_search_config(
    goal: dict[str, Any], state: dict[str, Any], policy: str, trial: int, fixed: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Next configuration of bo_tpe or config_random; deterministic for (goal, history, trial).

    Optuna is rebuilt from the run's history at every decision, so a backend restart gives
    the same proposal. A proposal equal to an already trained configuration is told its known
    accuracy and drawn again, so every trial trains a new configuration.
    """
    import optuna
    from optuna.distributions import CategoricalDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = config_space(goal, state)
    if policy == "fedprox":
        space = {**space, "proximal_mu": FEDPROX_MUS}
    if fixed:
        # A fixed-structure method tunes only what its structure leaves free.
        space = {name: ((fixed[name],) if name in fixed else values) for name, values in space.items()}
    distributions = {name: CategoricalDistribution(list(values)) for name, values in space.items()}
    seed = policy_seed(goal, 1000 + trial) % (2**32)
    if policy != "config_random":
        sampler: Any = optuna.samplers.TPESampler(seed=seed, n_startup_trials=TPE_STARTUP_TRIALS, multivariate=True)
    else:
        sampler = optuna.samplers.RandomSampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    known: dict[tuple, float] = {}
    for params, accuracy in config_history(goal, state):
        if any(params.get(name) not in values for name, values in space.items()):
            continue  # e.g. a baseline outside the searched space
        params = {name: params[name] for name in space}
        study.add_trial(optuna.trial.create_trial(params=params, distributions=distributions, value=accuracy))
        known.setdefault(tuple(params[n] for n in space), accuracy)
    for _ in range(CONFIG_MAX_DRAWS):
        proposal = study.ask(distributions)
        params = dict(proposal.params)
        key = tuple(params[n] for n in space)
        if key not in known:
            return params
        study.tell(proposal, known[key])
    raise RuntimeError("no untried configuration found")


def hyperband_schedule(rounds: int) -> list[int]:
    """Rounds of every Hyperband trial, in order (rung by rung)."""
    return [-(-rounds // divisor) for count, divisor in HYPERBAND_RUNGS for _ in range(count)]


def _random_configs(goal: dict[str, Any], state: dict[str, Any], count: int) -> list[dict[str, Any]]:
    """``count`` distinct configurations drawn uniformly from the space, never the baseline's."""
    import itertools

    space = config_space(goal, state)
    names = list(space)
    baseline = (goal["topology"], goal["aggregation"], goal["sync_mode"], 1.0, _baseline_batch(state))
    grid = [dict(zip(names, values)) for values in itertools.product(*(space[n] for n in names))]
    grid = [params for params in grid if tuple(params[n] for n in CONFIG_PARAMS) != baseline]
    return random.Random(policy_seed(goal, 2000)).sample(grid, count)


def _hyperband_params(goal: dict[str, Any], state: dict[str, Any], trial: int) -> dict[str, Any]:
    first, second, _ = (count for count, _ in HYPERBAND_RUNGS)
    schedule = hyperband_schedule(int(goal["rounds"]))
    if trial < first:
        params, rung = _random_configs(goal, state, first)[trial], 0
    else:
        rung = 1 if trial < first + second else 2
        measured = [
            (float(item["validation_accuracy"]), index, item["search_params"])
            for index, item in enumerate(state.get("experiments", []))
            if item.get("step") == ABLATION_STEP and item.get("status", "completed") == "completed"
            and isinstance(item.get("validation_accuracy"), (int, float))
            and (item.get("search_params") or {}).get("rung") == rung - 1
        ]
        # Highest validation accuracy first; ties go to the earlier trial.
        ranked = [params for _, _, params in sorted(measured, key=lambda m: (-m[0], m[1]))]
        position = trial - first if rung == 1 else 0
        if position >= len(ranked):
            raise ValueError("Hyperband cannot promote: too few measured configurations in the previous rung")
        params = ranked[position]
    params = {name: params[name] for name in CONFIG_PARAMS}
    full = schedule[trial] >= int(goal["rounds"])
    return {**params, "rung": rung, "rounds": schedule[trial], "full_budget": full}


def config_trials_done(state: dict[str, Any]) -> int:
    return sum(
        1 for item in state.get("experiments", [])
        if item.get("step") == ABLATION_STEP and item.get("status", "completed") == "completed"
    )


def config_policy_decision(
    goal: dict[str, Any], state: dict[str, Any], minutes_left: float, proposal: dict[str, Any] | None = None
) -> Decision | None:
    """Next configuration of a literature baseline, or finish when its trials are done.

    For maestro_llm the configuration comes from its agents: without ``proposal`` this returns
    None while a trial is due, so the supervisor asks them (Supervisor._maestro_decision)."""
    policy = str(goal.get("decision_policy"))
    source = f"policy_{policy}"
    items = [item for item in state.get("experiments", []) if item.get("step") == ABLATION_STEP]
    done = sum(1 for item in items if item.get("status", "completed") == "completed")
    failed = len(items) - done
    trials = len(hyperband_schedule(int(goal["rounds"]))) if policy == "hyperband" else CONFIG_TRIALS[policy]
    if done >= trials or failed >= CONFIG_MAX_FAILURES or minutes_left <= 0:
        outcome = "no_worthwhile_action" if done >= trials else "blocked"
        summary = f"{done} of {trials} configurations trained ({policy})."
        return Decision("finish_workflow", {"outcome": outcome, "summary": summary}, summary, source)
    base = state.get("baseline_architecture")
    if not isinstance(base, dict):
        raise ValueError("a configuration policy needs the trained baseline architecture")
    if policy in ("maestro_llm", *SLM_DIRECT_POLICIES) and proposal is None:
        return None
    if policy in SLM_DIRECT_POLICIES and proposal.get("finish"):
        why = str(proposal.get("why") or "SLM Agent: finish.")
        return Decision("finish_workflow", {"outcome": "no_worthwhile_action", "summary": why[:300]}, why, source)
    extra: dict[str, Any] = {}
    if policy == "maestro_rules":
        bandwidth = goal.get("link_bandwidth_mbps")
        if not isinstance(bandwidth, (int, float)):
            raise ValueError("maestro_rules needs goal['link_bandwidth_mbps'], measured before the run")
        rule = maestro_rule_topology(float(bandwidth))
        epochs = maestro_rule_epochs(1.0, int(goal["local_epochs"]))
        structure = {"topology": MAESTRO_TOPOLOGY[rule], "aggregation": "fedavg", "sync_mode": "sync"}
        why = (f"FL-MAESTRO RuleBasedJoint: mean link bandwidth {float(bandwidth):.1f} Mbps -> {rule} "
               f"({structure['topology']} here); battery 1.0 -> {epochs} local epochs; data-size weighting; sync.")
        extra["local_epochs"] = epochs
    elif policy in LITERATURE_TOPOLOGIES:
        topology, cite = LITERATURE_TOPOLOGIES[policy]
        structure = {"topology": topology, "aggregation": "uniform", "sync_mode": "sync"}
        why = f"Fixed literature topology ({cite}): {topology}, uniform weights, sync."
    elif policy == "fedprox":
        structure = {"topology": goal["topology"], "aggregation": goal["aggregation"], "sync_mode": goal["sync_mode"]}
        why = "FedProx (Li et al., MLSys 2020) on the baseline's topology, aggregation and sync."
    if policy in FIXED_STRUCTURE_POLICIES or policy == "fedprox":
        if done == 0:
            params = {**structure, "lr_factor": 1.0, "batch_size": _baseline_batch(state)}
            if policy == "fedprox":
                params["proximal_mu"] = FEDPROX_FIRST_MU
            why += " Trial 1: the method's own configuration."
        else:
            params = next_search_config(goal, state, policy, done, fixed=structure)
            why += (f" Trial {done + 1}: TPE, structure fixed: lr x{params['lr_factor']:g}, batch {params['batch_size']}"
                    + (f", mu {params['proximal_mu']:g}" if "proximal_mu" in params else "") + ".")
    elif policy == "maestro_llm":
        params = {name: proposal["params"][name] for name in CONFIG_PARAMS}
        why = str(proposal.get("why") or "FL-MAESTRO agents.")
    elif policy in SLM_DIRECT_POLICIES:
        params = {name: proposal["params"][name] for name in (*CONFIG_PARAMS, "model")}
        why = str(proposal.get("why") or "SLM Agent.")
        base = slm_direct.model_architecture(base, str(params["model"]))
    elif policy == "direct_fixed":
        params = dict(DIRECT_FIXED_CONFIG)
        why = "Fixed configuration (the SLM Agent's most frequent first choice), no feedback."
        base = slm_direct.model_architecture(base, str(params["model"]))
    elif policy == "direct_tpe":
        params = direct_tpe_config(goal, state, done)
        why = f"TPE over the SLM Agent's space {done + 1}/{trials}: " + ", ".join(f"{k}={v}" for k, v in params.items()) + "."
        base = slm_direct.model_architecture(base, str(params["model"]))
    elif policy == "direct_random":
        params = direct_random_config(goal, state, done)
        why = f"Random configuration {done + 1}/{trials}: " + ", ".join(f"{k}={v}" for k, v in params.items()) + "."
        base = slm_direct.model_architecture(base, str(params["model"]))
    elif policy == "hyperband":
        params = _hyperband_params(goal, state, done)
        extra["rounds"] = params["rounds"]
        why = (f"Hyperband trial {done + 1}/{trials} (rung {params['rung']}, {params['rounds']} rounds): "
               + ", ".join(f"{k}={params[k]}" for k in CONFIG_PARAMS) + ".")
    else:
        params = next_search_config(goal, state, policy, done)
        name = "TPE" if policy == "bo_tpe" else "Random"
        why = f"{name} configuration trial {done + 1}/{trials}: " + ", ".join(f"{k}={v}" for k, v in params.items()) + "."
    architecture = _config_architecture(base, float(params["lr_factor"]), int(params["batch_size"]),
                                        float(params.get("proximal_mu", 0.0)))
    arguments = {
        "label": f"{policy} {done + 1}",
        "architecture": architecture,
        "topology": params["topology"],
        "aggregation": params["aggregation"],
        "sync_mode": params["sync_mode"],
        "index": done,
        "search_params": params,
        **extra,
    }
    return Decision(ABLATION_STEP, arguments, why, source)


def prompt_state(goal: dict[str, Any], state: dict[str, Any], cluster: dict[str, Any], minutes_left: float) -> dict[str, Any]:
    """Compact evidence for the decision prompt (kept well under 1,500 characters)."""
    recent = [
        {
            key: item.get(key)
            for key in ("step", "status", "validation_accuracy", "macro_f1", "architecture", "topology", "aggregation", "partial_rounds", "error")
            if item.get(key) is not None
        }
        for item in state.get("experiments", [])[-3:]
    ]
    for item in recent:
        if isinstance(item.get("error"), str):
            item["error"] = item["error"][:160]
    return {
        "goal": {
            "dataset": goal["dataset"],
            # The label skew of the workers' shards (dirichlet_a01 = strongly non-IID):
            # the measured value of a topology or model search depends on it.
            "dataset_split": goal.get("dataset_split"),
            # Fair runs measure every search step; otherwise each step spends the budget.
            "measure_each_step": bool(goal.get("measure_each_step")),
            "target_validation_accuracy": goal["target_accuracy"],
            "experiments_left": int(goal["max_experiments"]) - experiments_used(state),
            "minutes_left": int(max(0, minutes_left)),
        },
        "completed_steps": state.get("completed_steps", []),
        "best": state.get("best"),
        "recent_experiments": recent,
        "nas_architecture_found": bool(state.get("nas_architecture")),
        "pruned_model": (state.get("pruning") or {}).get("compression"),
        "continuations": [
            {key: item.get(key) for key in ("validation_accuracy", "improved")}
            for item in state.get("continuations") or []
        ],
        "selected_topology": state.get("selected_topology"),
        "selected_aggregation": state.get("selected_aggregation"),
        "selected_sync_mode": state.get("selected_sync_mode"),
        "cluster": cluster,
        **({"cost": cost_state(goal, state)} if goal.get("cost_aware") else {}),
    }


def _experiment_minutes(item: dict[str, Any]) -> float | None:
    from datetime import datetime

    try:
        started = datetime.fromisoformat(str(item["started_at"]))
        completed = datetime.fromisoformat(str(item["completed_at"]))
    except (KeyError, TypeError, ValueError):
        return None
    return max(0.0, (completed - started).total_seconds() / 60.0)


def _seconds_per_round(goal: dict[str, Any], state: dict[str, Any]) -> float:
    """Measured wall-clock seconds per training round of this run (newest full training)."""
    for item in reversed(state.get("experiments", [])):
        if item.get("kind") == "decentralized" and item.get("rounds_completed"):
            minutes = _experiment_minutes(item)
            if minutes:
                return 60.0 * minutes / int(item["rounds_completed"])
    return 30.0


def step_cost_estimates(goal: dict[str, Any], state: dict[str, Any], workers: int = 8) -> dict[str, dict[str, float]]:
    """Estimated communication (MB) and minutes of each search step, including its measurement.

    Traffic = rounds x workers x mean out-degree x model size; the model is the run's current
    one (a NAS step may pick a larger one). Minutes use the run's measured seconds per round.
    """
    architecture = tuning_architecture(state) or {}
    parameters = int(architecture.get("parameter_count") or 0) or 30000
    model_mb = parameters * (COST_AWARE_BYTES_PER_PARAMETER if goal.get("cost_aware") else BYTES_PER_PARAMETER) / 1e6
    rounds = int(goal["rounds"])
    topology = state.get("selected_topology") or goal["topology"]
    degree = mean_out_degree(topology, workers)
    per_round_s = _seconds_per_round(goal, state)
    sweep_rounds = min(COST_AWARE_SWEEP_ROUNDS if goal.get("cost_aware") else TOPOLOGY_SWEEP_ROUNDS, rounds)
    measure_mb = rounds * workers * degree * model_mb
    measure_min = rounds * per_round_s / 60.0
    estimates: dict[str, dict[str, float]] = {}
    nas_rounds = COST_AWARE_NAS_FEDERATED_ROUNDS if goal.get("cost_aware") else NAS_FEDERATED_ROUNDS
    nas_mb = NAS_FINALISTS_CHECKED * nas_rounds * workers * mean_out_degree("mesh", workers) * model_mb
    estimates["run_nas"] = {
        "comm_mb": nas_mb + measure_mb,
        "minutes": int(goal.get("nas_budget_seconds", 600)) / 60.0 + NAS_FINALISTS_CHECKED * nas_rounds * per_round_s / 60.0 + measure_min,
    }
    # Local search only: candidates train on each worker's own data, nothing is exchanged.
    estimates["run_hpo"] = {"comm_mb": measure_mb, "minutes": 5.0 + measure_min}
    swept = COST_AWARE_SWEEP_TOPOLOGIES if goal.get("cost_aware") else ("directed_ring", "bidirectional_ring", "mesh", "chain", "star")
    topology_degrees = sum(mean_out_degree(name, workers) for name in swept)
    estimates["optimize_topology"] = {
        # Its measurement trains the selected graph; mesh is the most expensive outcome.
        "comm_mb": sweep_rounds * workers * topology_degrees * model_mb + rounds * workers * mean_out_degree("mesh", workers) * model_mb,
        "minutes": len(swept) * sweep_rounds * per_round_s / 60.0 + measure_min,
    }
    for sweep in ("optimize_aggregation", "optimize_sync"):
        estimates[sweep] = {
            "comm_mb": SWEEP_CANDIDATES[sweep] * sweep_rounds * workers * degree * model_mb + measure_mb,
            "minutes": SWEEP_CANDIDATES[sweep] * sweep_rounds * per_round_s / 60.0 + measure_min,
        }
    estimates["learn_topology"] = {
        "comm_mb": 2 * workers * mean_out_degree("mesh", workers) * model_mb + rounds * workers * 3.0 * model_mb,
        "minutes": 2 * per_round_s / 60.0 + measure_min,
    }
    return {name: {key: round(value, 1) for key, value in item.items()} for name, item in estimates.items()}


def cost_state(goal: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Cost evidence of the cost-aware agent: spent so far, and each allowed step's estimate."""
    spent_mb = sum(float(item.get("comm_mb") or 0.0) for item in state.get("experiments", []))
    spent_min = sum(_experiment_minutes(item) or 0.0 for item in state.get("experiments", []))
    allowed = [step for step in allowed_steps(goal, state) if step != "finish_workflow"]
    estimates = step_cost_estimates(goal, state)
    return {
        "spent_comm_mb": round(spent_mb, 1),
        "spent_minutes": round(spent_min, 1),
        "step_estimates": {step: estimates[step] for step in allowed if step in estimates},
    }


def decision_messages(state_json: dict[str, Any]) -> list[dict[str, str]]:
    prompt = SYSTEM_PROMPT_COST_AWARE if "cost" in state_json else SYSTEM_PROMPT
    return [
        {
            "role": "system",
            "content": prompt
            + "\nState: "
            + json.dumps(state_json, ensure_ascii=False, separators=(",", ":"), default=str),
        },
        {"role": "user", "content": "Choose the next step."},
    ]


TRANSIENT_ERROR = re.compile(
    r"timed? ?out|timeout|memory|oom|resource exhausted|connection|unreachable|"
    # numpy's MemoryError text: the coordinator was short of RAM at that moment.
    r"unable to allocate|"
    r"reset by peer|refused|temporarily|busy|503|502|"
    # A coordinator or worker service restart interrupts the group, not the method.
    r"interrupted|restarted",
    re.IGNORECASE,
)


def is_transient_failure(error: str | None) -> bool:
    return bool(error) and bool(TRANSIENT_ERROR.search(error or ""))


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def summarize_group(group: dict[str, Any]) -> dict[str, Any]:
    """Extract the measured outcome of a finished master experiment group."""
    summary: dict[str, Any] = {
        "group_id": group.get("group_id"),
        "kind": group.get("kind"),
        "status": group.get("status"),
    }
    if group.get("error"):
        summary["error"] = str(group["error"])[:500]
    traffic = group_traffic(group)
    if traffic is not None:
        summary["comm_mb"] = traffic["comm_mb"]
        if group.get("kind") == "decentralized":
            summary["mb_per_round"] = traffic["mb_per_round"]
    kind = group.get("kind")
    if kind == "decentralized":
        runs = [run for run in group.get("runs", []) if isinstance(run, dict) and run.get("rounds")]
        if runs:
            final_round = runs[-1]["rounds"][-1]
            workers = final_round.get("workers", {}) if isinstance(final_round, dict) else {}
            accuracies = [
                float(metrics["validation_accuracy"])
                for metrics in workers.values()
                if isinstance(metrics, dict) and isinstance(metrics.get("validation_accuracy"), (int, float))
            ]
            f1_scores = [
                float(metrics["validation_macro_f1"])
                for metrics in workers.values()
                if isinstance(metrics, dict) and isinstance(metrics.get("validation_macro_f1"), (int, float))
            ]
            summary["validation_accuracy"] = _mean(accuracies)
            summary["macro_f1"] = _mean(f1_scores)
            summary["rounds_completed"] = len(runs[-1]["rounds"])
            summary["worker_count"] = len(workers)
        summary["topology"] = group.get("topology")
        summary["aggregation"] = group.get("aggregation", "fedavg")
        summary["sync_mode"] = group.get("sync_mode", "sync")
        partial_rounds = 0
        for run in runs:
            for round_row in run.get("rounds", []):
                workers = round_row.get("workers", {}) if isinstance(round_row, dict) else {}
                if any(isinstance(row, dict) and row.get("missing_peers") for row in workers.values()):
                    partial_rounds += 1
        summary["partial_rounds"] = partial_rounds
        architecture = group.get("architecture")
        if isinstance(architecture, dict):
            summary["architecture"] = architecture.get("id") or architecture.get("model_id")
            summary["parameter_count"] = architecture.get("parameter_count")
        learning = group.get("topology_learning")
        if isinstance(learning, dict):
            summary["topology_learning"] = {
                key: learning.get(key)
                for key in ("edges", "mesh_edges", "ring_added_for_connectivity", "iterations", "objective", "senders")
            }
    elif kind == "dataset_architecture_search":
        architecture = group.get("selected_architecture")
        if isinstance(architecture, dict):
            summary["selected_architecture"] = architecture
            summary["architecture"] = architecture.get("id") or architecture.get("model_id")
            summary["parameter_count"] = group.get("selected_parameter_count")
        selection = group.get("selection")
        candidate = selection.get("selected_candidate") if isinstance(selection, dict) else None
        if isinstance(candidate, dict):
            for key in ("mean_validation_accuracy", "validation_accuracy"):
                if isinstance(candidate.get(key), (int, float)):
                    summary["search_validation_accuracy"] = float(candidate[key])
                    break
    elif kind == "hyperparameter_search":
        architecture = group.get("selected_architecture")
        if isinstance(architecture, dict):
            summary["selected_architecture"] = architecture
            summary["architecture"] = architecture.get("id")
            summary["parameter_count"] = architecture.get("parameter_count")
        if isinstance(group.get("selected_hyperparameters"), dict):
            summary["hyperparameters"] = group["selected_hyperparameters"]
        selection = group.get("selection")
        candidate = selection.get("selected_candidate") if isinstance(selection, dict) else None
        if isinstance(candidate, dict) and isinstance(candidate.get("validation_accuracy"), (int, float)):
            summary["search_validation_accuracy"] = float(candidate["validation_accuracy"])
    elif kind == "topology_optimization":
        selected = group.get("selected_configuration")
        dimension = group.get("dimension", "topology")
        summary["dimension"] = dimension
        # Mean final-round worker validation accuracy per candidate (the sweep
        # selection; the master's reward choice stays in selected_configuration).
        by_candidate = sweep_validation_by_candidate(group)
        if by_candidate:
            summary["candidate_validation_accuracy"] = by_candidate
            summary["candidate_ranking_metric"] = sweep_ranking_metric(group)
            summary["most_accurate_candidate"] = max(by_candidate, key=lambda key: (by_candidate[key], key))
        if isinstance(selected, dict):
            summary["topology"] = selected.get("topology")
            if dimension == "topology":
                summary["selected_topology"] = selected.get("topology")
            elif dimension == "aggregation":
                summary["selected_aggregation"] = selected.get("aggregation")
            else:
                summary["selected_sync_mode"] = selected.get("sync_mode")
    return summary


def group_traffic(group: dict[str, Any]) -> dict[str, float] | None:
    """Bytes all workers sent in a master group (every run and round), in MB, and MB per round
    of its newest run; None when the group reports no per-round traffic (e.g. HPO, local only)."""
    total = 0.0
    seen = False
    newest: list[float] = []
    for run in group.get("runs") or []:
        if not isinstance(run, dict):
            continue
        per_round: list[float] = []
        for round_row in run.get("rounds") or []:
            workers = round_row.get("workers") if isinstance(round_row, dict) else None
            if not isinstance(workers, dict):
                continue
            sent = [float(m["bytes_sent"]) for m in workers.values() if isinstance(m, dict) and isinstance(m.get("bytes_sent"), (int, float))]
            if sent:
                seen = True
                per_round.append(sum(sent))
                total += sum(sent)
        if per_round:
            newest = per_round
    if not seen:
        return None
    return {
        "comm_mb": round(total / 1e6, 3),
        "mb_per_round": round(sum(newest) / len(newest) / 1e6, 4) if newest else 0.0,
    }


def _final_round_accuracy(workers: dict[str, Any], key: str) -> float | None:
    values = [item.get(key) for item in workers.values() if isinstance(item, dict)]
    if not values or not all(isinstance(value, (int, float)) for value in values):
        return None
    return sum(float(value) for value in values) / len(values)


def sweep_validation_by_candidate(group: dict[str, Any]) -> dict[str, float]:
    """Mean final-round validation accuracy of each completed sweep candidate.

    Every other decision of a run (keep or revert, best model) uses the shared,
    class-balanced global validation split. A worker's own validation slice is
    non-IID, and it favours sparse graphs, whose models fit their own slice. So the
    sweep ranks by the global split whenever every candidate reports it, and only
    otherwise by the workers' own slices.
    """
    key = {"sync": "sync_mode"}.get(group.get("dimension", "topology"), group.get("dimension", "topology"))
    finished = [
        run
        for run in group.get("runs") or []
        if isinstance(run, dict) and run.get("status") == "completed" and run.get("rounds") and isinstance(run.get(key), str)
    ]
    workers_of = [((run["rounds"][-1] or {}).get("workers") or {}) for run in finished]
    metric = (
        "global_validation_accuracy"
        if workers_of and all(_final_round_accuracy(w, "global_validation_accuracy") is not None for w in workers_of)
        else "validation_accuracy"
    )
    values: dict[str, list[float]] = {}
    for run, workers in zip(finished, workers_of):
        accuracy = _final_round_accuracy(workers, metric)
        if accuracy is None and metric == "validation_accuracy":
            accuracy = _final_round_accuracy(workers, "accuracy")
        if accuracy is not None:
            values.setdefault(run[key], []).append(accuracy)
    return {name: round(sum(items) / len(items), 6) for name, items in values.items()}


def sweep_ranking_metric(group: dict[str, Any]) -> str:
    """Which validation split sweep_validation_by_candidate ranked this sweep by."""
    key = {"sync": "sync_mode"}.get(group.get("dimension", "topology"), group.get("dimension", "topology"))
    finished = [
        ((run["rounds"][-1] or {}).get("workers") or {})
        for run in group.get("runs") or []
        if isinstance(run, dict) and run.get("status") == "completed" and run.get("rounds") and isinstance(run.get(key), str)
    ]
    if finished and all(_final_round_accuracy(w, "global_validation_accuracy") is not None for w in finished):
        return "global_validation_accuracy"
    return "validation_accuracy"


def group_progress(group: dict[str, Any]) -> float | None:
    if group.get("kind") != "decentralized":
        return None
    rounds = group.get("rounds")
    runs = group.get("runs") or []
    if not isinstance(rounds, int) or rounds <= 0 or not runs:
        return None
    completed = len(runs[-1].get("rounds", [])) if isinstance(runs[-1], dict) else 0
    return round(min(1.0, completed / rounds), 3)
