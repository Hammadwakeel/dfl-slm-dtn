"""The sweeps select the candidate with the highest validation accuracy (the run's objective)."""
from __future__ import annotations

import json
from typing import Any

import pytest

from app.services.supervisor_policy import (
    default_goal,
    summarize_group,
    sweep_ranking_metric,
    sweep_validation_by_candidate,
    tool_definitions,
)
from tests.test_supervisor import NAS_ARCHITECTURE, FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions, tool_call  # noqa: F401

FAIR = dict(measure_each_step=True, max_experiments=7, dataset_split="dirichlet_a05")
# Reward picks chain, but mesh has the highest validation accuracy (as in the MNIST seed-42 sweep).
SWEEP_ACCURACY = {"directed_ring": 0.9757, "bidirectional_ring": 0.9793, "mesh": 0.9866, "chain": 0.9803, "star": 0.9737}


def sweep_runs(dimension_key: str, accuracies: dict[str, float]) -> list[dict[str, Any]]:
    return [
        {
            dimension_key: name,
            "status": "completed",
            "rounds": [
                {"workers": {"worker1": {"validation_accuracy": value + 0.002}, "worker2": {"validation_accuracy": value - 0.002}}},
            ],
        }
        for name, value in accuracies.items()
    ]


def test_validation_by_candidate_averages_workers_and_skips_failed_runs() -> None:
    runs = sweep_runs("topology", {"mesh": 0.98, "chain": 0.97})
    runs.append({"topology": "star", "status": "failed", "rounds": [{"workers": {"w": {"validation_accuracy": 0.99}}}]})
    group = {"kind": "topology_optimization", "dimension": "topology", "runs": runs}
    assert sweep_validation_by_candidate(group) == {"mesh": 0.98, "chain": 0.97}


def test_sync_sweeps_are_keyed_by_sync_mode() -> None:
    group = {"kind": "topology_optimization", "dimension": "sync", "runs": sweep_runs("sync_mode", {"sync": 0.98, "async": 0.97})}
    assert sweep_validation_by_candidate(group) == {"sync": 0.98, "async": 0.97}


def test_summary_records_the_most_accurate_candidate_next_to_the_reward_choice() -> None:
    group = {
        "group_id": "optimize-1",
        "kind": "topology_optimization",
        "status": "completed",
        "dimension": "topology",
        "selected_configuration": {"topology": "chain"},
        "runs": sweep_runs("topology", SWEEP_ACCURACY),
    }
    summary = summarize_group(group)
    assert summary["selected_topology"] == "chain"
    assert summary["most_accurate_candidate"] == "mesh"
    assert summary["candidate_validation_accuracy"]["mesh"] == pytest.approx(0.9866)


def test_sweep_tools_say_they_select_by_validation_accuracy() -> None:
    steps = ["optimize_topology", "optimize_aggregation", "optimize_sync"]
    for tool in tool_definitions(steps):
        assert "highest accuracy on the shared global validation split" in tool["function"]["description"]
        assert "reward" not in tool["function"]["description"]


class SweepCluster(FakeCluster):
    """A topology sweep whose reward picks chain while mesh is the most accurate."""

    def results(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = super().results(*args, **kwargs)
        for group in result["groups"]:
            if group.get("kind") == "topology_optimization" and group.get("dimension") == "topology":
                group["selected_configuration"] = {"topology": "chain"}
                group["runs"] = sweep_runs("topology", SWEEP_ACCURACY)
        return result


def test_the_sweep_keeps_the_most_accurate_candidate_not_the_reward_choice(sessions) -> None:  # noqa: F811
    cluster = SweepCluster()
    slm = FakeSLM([
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, target_accuracy=0.999))
    finished = run_until_done(supervisor, run["id"], ticks=120)
    sweep = next(item for item in finished["state"]["experiments"] if item["step"] == "optimize_topology")
    assert sweep["selected_topology"] == "mesh" and sweep["reward_selected"] == "chain"
    topologies = [a["parameters"]["topology"] for a in cluster.actions if a["action"] == "set_topology"]
    # The measurement after the sweep trains on the selected topology.
    assert topologies[-1] == "mesh"


class TiedAggregationCluster(FakeCluster):
    """An aggregation sweep where trimmed_mean only ties the current rule, fedavg."""

    def results(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = super().results(*args, **kwargs)
        for group in result["groups"]:
            if group.get("kind") == "topology_optimization" and group.get("dimension") == "aggregation":
                group["selected_configuration"] = {"aggregation": "uniform"}
                group["runs"] = sweep_runs(
                    "aggregation", {"fedavg": 0.9825, "uniform": 0.9795, "metropolis": 0.9805, "trimmed_mean": 0.9825}
                )
        return result


def test_a_tied_sweep_keeps_the_current_setting(sessions) -> None:  # noqa: F811
    cluster = TiedAggregationCluster()
    slm = FakeSLM([
        tool_call("optimize_aggregation", {}, "Compare aggregation rules."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, target_accuracy=0.999, aggregation="fedavg"))
    finished = run_until_done(supervisor, run["id"], ticks=120)
    sweep = next(item for item in finished["state"]["experiments"] if item["step"] == "optimize_aggregation")
    assert sweep["selected_aggregation"] == "fedavg" and sweep["most_accurate_candidate"] == "fedavg"


BASELINE_ARCHITECTURE = {"id": "seed-baseline", "model_type": "custom", "dataset_name": "mnist", "parameter_count": 9000}


@pytest.mark.parametrize("first_step, expected", [
    (None, BASELINE_ARCHITECTURE),
    ("run_nas", NAS_ARCHITECTURE),
])
def test_the_sweep_ranks_candidates_with_the_run_architecture(sessions, first_step, expected) -> None:  # noqa: F811
    cluster = SweepCluster()
    cluster.model_report = {"architecture": BASELINE_ARCHITECTURE}
    calls = [tool_call(first_step, {}, "Search first.")] if first_step else []
    slm = FakeSLM([
        *calls,
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, target_accuracy=0.999))
    run_until_done(supervisor, run["id"], ticks=160)
    sweep_action = next(a for a in cluster.actions if a["action"] == "optimize_topology")
    # The candidates are ranked with the model the run trains next, not the fixed sweep CNN.
    assert sweep_action["parameters"]["architecture"] == expected


def test_sweeps_rank_by_the_global_validation_split_when_every_candidate_reports_it() -> None:
    # As in the MNIST seed-17 sweep: chain fits the workers' own slices, mesh generalizes.
    local = {"mesh": 0.9803, "chain": 0.9812}
    global_ = {"mesh": 0.9825, "chain": 0.9340}
    runs = [
        {
            "topology": name,
            "status": "completed",
            "rounds": [{"workers": {
                "worker1": {"validation_accuracy": local[name], "global_validation_accuracy": global_[name]},
                "worker2": {"validation_accuracy": local[name], "global_validation_accuracy": global_[name]},
            }}],
        }
        for name in local
    ]
    group = {"dimension": "topology", "runs": runs}
    assert sweep_validation_by_candidate(group) == global_
    assert sweep_ranking_metric(group) == "global_validation_accuracy"
    # If any worker lacks the global split, the whole sweep falls back to the local slices.
    del runs[0]["rounds"][0]["workers"]["worker2"]["global_validation_accuracy"]
    assert sweep_validation_by_candidate(group) == local
    assert sweep_ranking_metric(group) == "validation_accuracy"
