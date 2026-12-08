"""The sweeps select the candidate with the highest validation accuracy (the run's objective)."""
from __future__ import annotations

import json
from typing import Any

import pytest

from app.services.supervisor_policy import (
    default_goal,
    summarize_group,
    sweep_validation_by_candidate,
    tool_definitions,
)
from tests.test_supervisor import FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions, tool_call  # noqa: F401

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
        assert "highest mean worker validation accuracy" in tool["function"]["description"]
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
