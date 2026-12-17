"""SLM Agent, direct configuration (decision_policy "slm_direct"; docs/slm-direct-plan.md).

The on-device SLM chooses each trial's whole configuration itself, with no search procedure:
no NAS search, no HPO search and no topology, aggregation or sync sweep. Per trial it sees the
task, every measured configuration with its validation accuracy, the data it sent and its
wall-clock, and a per-option cost table; it answers with one configuration or with "finish".

- Budget: the baseline plus at most 3 full trainings, as every literature arm.
- Every training after the baseline exchanges int8 weights.
- The model menu has two sizes: the run's baseline and a 3-block CNN (16-64-64 channels,
  kernel 5). The 3-block CNN is the architecture the NAS of earlier SLM agent runs selected on
  every dataset (on validation data); here it is a fixed option, not searched.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

TRIALS = 3
MODELS = ("small", "large")
TOPOLOGIES = ("directed_ring", "chain", "star", "bidirectional_ring", "exponential", "mesh")
LARGE_CHANNELS = (16, 64, 64)
LARGE_KERNEL = 5
BYTES_PER_PARAMETER = 1.0  # int8 exchange

SYSTEM_PROMPT = (
    "You are the SLM Agent that configures decentralized federated learning on 8 Jetson workers.\n"
    "Each trial trains one whole configuration for the run's rounds x local epochs from the same initial "
    "weights. The run's result is the trial with the best validation accuracy.\n"
    "Objective: the highest validation accuracy. Among configurations within 0.005 of each other, prefer the "
    "one that sends less data. Each trial also costs wall-clock time.\n"
    "Data is non-IID across workers, so peers must mix their models well. In a fixed round budget, denser "
    "graphs mix better: under non-IID data sparse graphs (directed_ring, chain, star) usually lose several "
    "accuracy points (Koloskova et al., ICML 2020). The mesh mixes best; the exponential graph sends 3/7 of the "
    "mesh's data but mixes more slowly, and whether it loses accuracy depends on the task.\n"
    "Strategy: first measure the configuration most likely to be the most accurate, on the densest graph. Then "
    "test a cheaper graph or a tuning change, one change at a time; the cheaper graph is worth keeping only if "
    "its measured accuracy is within 0.005 of the best.\n"
    "Options:\n"
    "- model: small (the baseline model of this task) or large (3 conv layers 16-64-64, kernel 5). Their "
    "parameter counts for this task are listed under Model sizes; the large model is not always the bigger one.\n"
    "- topology, with models each worker sends per round: directed_ring 1, chain 1.75, star 1.75 (through one "
    "hub), bidirectional_ring 2, exponential 3 (worker i sends to i+1, i+2, i+4), mesh 7.\n"
    "- aggregation: fedavg, uniform, metropolis, trimmed_mean.\n"
    "- sync_mode: sync, semi_sync, async.\n"
    "- lr_factor (times the baseline learning rate): 0.3, 1.0, 3.0. batch_size: one of the allowed batch sizes "
    "listed for the task.\n"
    "Use the measured trials: keep what raised accuracy, change what did not. Never repeat a trained "
    "configuration. Answer finish when another trial is unlikely to gain at least 0.005 validation accuracy.\n"
    "Reply with JSON only: {\"action\": \"train\" or \"finish\", \"model\": ..., \"topology\": ..., "
    "\"aggregation\": ..., \"sync_mode\": ..., \"lr_factor\": ..., \"batch_size\": ..., \"reason\": \"one sentence\"}"
)

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(content: Any) -> dict[str, Any]:
    if not isinstance(content, str):
        return {}
    # Qwen3 may think first; the answer is the last JSON object after it.
    content = content.split("</think>")[-1]
    match = _JSON.search(content)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _input_channels(base: dict[str, Any]) -> int:
    shape = base.get("input_shape") or [28, 28, 1]
    return int(shape[-1]) if shape else 1


def _num_classes(base: dict[str, Any]) -> int:
    if isinstance(base.get("num_classes"), int):
        return int(base["num_classes"])
    dense = [layer for layer in base.get("layers") or [] if layer.get("type") == "dense"]
    return int(dense[-1]["units"]) if dense else 10


def large_parameter_count(base: dict[str, Any]) -> int:
    """Parameters of the 3-block CNN (conv + batch norm per block, then the dense head)."""
    channels_in, total = _input_channels(base), 0
    for channels in LARGE_CHANNELS:
        total += LARGE_KERNEL * LARGE_KERNEL * channels_in * channels + channels + 4 * channels
        channels_in = channels
    classes = _num_classes(base)
    return total + channels_in * classes + classes


def large_architecture(base: dict[str, Any]) -> dict[str, Any]:
    """The 3-block CNN with the baseline's input, classes, normalization and initialization seed."""
    architecture = json.loads(json.dumps(base))
    layers: list[dict[str, Any]] = []
    for channels in LARGE_CHANNELS:
        layers += [
            {"type": "conv2d", "filters": channels, "kernel_size": LARGE_KERNEL, "strides": 1, "padding": "same",
             "activation": "relu"},
            {"type": "batch_normalization"},
            {"type": "max_pooling2d", "pool_size": 2},
        ]
    layers += [{"type": "global_average_pooling2d"}, {"type": "dense", "units": _num_classes(base), "activation": "linear"}]
    architecture.update(model_type="custom", layers=layers, id="large-cnn3", parameter_count=large_parameter_count(base))
    return architecture


def model_architecture(base: dict[str, Any], model: str) -> dict[str, Any]:
    return large_architecture(base) if model == "large" else json.loads(json.dumps(base))


def space(batch_sizes: tuple[int, ...], aggregations: tuple[str, ...], sync_modes: tuple[str, ...],
          lr_factors: tuple[float, ...]) -> dict[str, tuple]:
    return {
        "model": MODELS,
        "topology": TOPOLOGIES,
        "aggregation": aggregations,
        "sync_mode": sync_modes,
        "lr_factor": lr_factors,
        "batch_size": batch_sizes,
    }


def trial_cost_mb(parameters: int, topology: str, rounds: int, degree: Callable[[str], float], workers: int = 8) -> float:
    return rounds * workers * degree(topology) * parameters * BYTES_PER_PARAMETER / 1e6


def model_sizes_text(params_small: int, params_large: int) -> str:
    """Both models' parameter counts and which is bigger, from the task's actual architectures."""
    if params_large >= params_small:
        ratio = f"large has {params_large / max(params_small, 1):.1f}x the parameters of small"
    else:
        ratio = f"large has {params_small / max(params_large, 1):.1f}x fewer parameters than small"
    return f"Model sizes: small {params_small} parameters, large {params_large} parameters ({ratio})."


def state_text(goal: dict[str, Any], history: list[dict[str, Any]], params_small: int, params_large: int,
               degree: Callable[[str], float], trial: int, cluster: dict[str, Any],
               batch_sizes: tuple[int, ...] = (32, 64), twin: bool = True) -> str:
    """The SLM Agent's view of the run. ``twin=False`` (slm_direct_notwin, plan part M) removes the digital
    twin's feedback: the cluster state and every measured result; only which configurations were trained."""
    rounds = int(goal["rounds"])
    lines = [
        f"Task: {goal['dataset']} images, non-IID split {goal['dataset_split']}, {rounds} rounds x "
        f"{goal['local_epochs']} local epochs per trial. Trial {trial + 1} of {TRIALS}.",
        *([f"Cluster: {cluster.get('workers_ready')} workers ready, minimum free memory {cluster.get('min_free_mb')} MB."]
          if twin else []),
        model_sizes_text(params_small, params_large),
        f"Allowed batch sizes: {', '.join(str(b) for b in batch_sizes)}.",
        "Data one trial sends (MB, int8): "
        + "; ".join(
            f"{name} small {trial_cost_mb(params_small, name, rounds, degree):.0f} / large "
            f"{trial_cost_mb(params_large, name, rounds, degree):.0f}"
            for name in TOPOLOGIES
        )
        + ".",
    ]
    if not twin:
        lines.append("No measurements are available. Configurations already trained (do not repeat them):")
        for index, item in enumerate(history):
            p = item["params"]
            label = "baseline" if index == 0 else f"trial {index}"
            lines.append(f"- {label}: model={p['model']}, topology={p['topology']}, aggregation={p['aggregation']}, "
                         f"sync_mode={p['sync_mode']}, lr_factor={float(p['lr_factor']):g}, batch_size={p['batch_size']}")
        return "\n".join(lines)
    lines.append("Measured (validation accuracy, data sent, minutes):")
    best: dict[str, Any] | None = None
    for index, item in enumerate(history):
        label = "baseline (float32)" if index == 0 else f"trial {index}"
        p = item["params"]
        # Name what changed against the best so far, so a gain or loss is read against the right setting.
        changed = ""
        if index > 0 and best is not None:
            diff = [name for name in ("model", "topology", "aggregation", "sync_mode", "lr_factor", "batch_size")
                    if p.get(name) != best["params"].get(name)]
            changed = f" [changed vs best so far: {', '.join(diff) or 'nothing'}; {item['accuracy'] - best['accuracy']:+.4f}]"
        lines.append(
            f"- {label}: model={p['model']}, topology={p['topology']}, aggregation={p['aggregation']}, "
            f"sync_mode={p['sync_mode']}, lr_factor={float(p['lr_factor']):g}, batch_size={p['batch_size']}: "
            f"{item['accuracy']:.4f}, {item.get('comm_mb') or 0:.0f} MB, {item.get('minutes') or 0:.1f} min{changed}"
        )
        if best is None or item["accuracy"] > best["accuracy"]:
            best = item
    if best is not None:
        lines.append(f"Best so far: {best['accuracy']:.4f}.")
    return "\n".join(lines)


def validate(raw: dict[str, Any], legal: dict[str, tuple], defaults: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Every value legal, else the default for that value (the repair is logged)."""
    chosen: dict[str, Any] = {}
    repairs = []
    for name, values in legal.items():
        value = raw.get(name)
        if name == "lr_factor" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
        if name == "batch_size" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = int(value)
        if isinstance(value, str):
            value = value.strip().lower()
        if value in values:
            chosen[name] = value
        else:
            chosen[name] = defaults[name]
            repairs.append(f"{name}: {raw.get(name)!r} -> {defaults[name]!r}")
    return chosen, repairs


def _key(params: dict[str, Any]) -> tuple:
    return tuple(params.get(name) for name in ("model", "topology", "aggregation", "sync_mode", "lr_factor", "batch_size"))


def propose(
    model_call: Callable[[list[dict[str, Any]], Any], dict[str, Any]],
    goal: dict[str, Any],
    history: list[dict[str, Any]],
    legal: dict[str, tuple],
    defaults: dict[str, Any],
    params_small: int,
    params_large: int,
    degree: Callable[[str], float],
    trial: int,
    cluster: dict[str, Any],
    twin: bool = True,
) -> dict[str, Any]:
    """One SLM call (one retry if the answer repeats a trained configuration).

    Returns {"finish": bool, "params", "why", "calls", "models", "repairs"}.
    """
    user = state_text(goal, history, params_small, params_large, degree, trial, cluster,
                      tuple(legal.get("batch_size") or (32, 64)), twin)
    trained = {_key(item["params"]) for item in history}
    calls, models, repairs_all = 0, set(), []
    note = ""
    for _attempt in range(2):
        calls += 1
        message = model_call([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user + note}], None)
        if isinstance(message, dict) and isinstance(message.get("_model"), str):
            models.add(message["_model"])
        raw = parse_json(message.get("content") if isinstance(message, dict) else None)
        reason = str(raw.get("reason") or "")[:400]
        if str(raw.get("action", "")).strip().lower() == "finish" and trial > 0:
            return {"finish": True, "params": None, "why": f"SLM Agent: finish. {reason}", "calls": calls,
                    "models": sorted(models), "repairs": repairs_all}
        params, repairs = validate(raw, legal, defaults)
        repairs_all += repairs
        if _key(params) not in trained:
            return {"finish": False, "params": params, "why": f"SLM Agent: {reason}", "calls": calls,
                    "models": sorted(models), "repairs": repairs_all}
        note = "\nThat configuration was already trained; choose a different one or finish."
    # Two repeats: nothing new to learn from another trial.
    return {"finish": trial > 0, "params": None if trial > 0 else defaults, "why": "SLM Agent repeated a trained configuration.",
            "calls": calls, "models": sorted(models), "repairs": repairs_all + ["repeat"]}
