"""SLM v2: sweeps select by validation accuracy; the prompt shows earlier measured step gains."""
from __future__ import annotations

import json
from typing import Any

import pytest

from app.routers.supervisor import GoalRequest
from app.services.supervisor_policy import (
    GREEDY_PRIORS,
    default_goal,
    prompt_state,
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


def test_v2_tools_say_they_select_by_validation_accuracy_and_v1_tools_are_unchanged() -> None:
    steps = ["optimize_topology", "optimize_aggregation", "optimize_sync", "run_nas"]
    v1 = {tool["function"]["name"]: tool["function"]["description"] for tool in tool_definitions(steps)}
    v2 = {tool["function"]["name"]: tool["function"]["description"] for tool in tool_definitions(steps, 2)}
    assert "reward" in v1["optimize_topology"]
    for name in steps[:3]:
        assert "highest mean worker validation accuracy" in v2[name]
    assert v1["run_nas"] == v2["run_nas"]


def test_v2_prompt_shows_the_pilot_step_gains_of_the_split_and_v1_does_not() -> None:
    state = {"completed_steps": [], "experiments": []}
    cluster = {"workers_ready": 8, "min_free_mb": 2000}
    v1 = prompt_state(default_goal(**FAIR), state, cluster, 300)
    v2 = prompt_state(default_goal(**FAIR, slm_version=2), state, cluster, 300)
    assert "history_mean_gain_points" not in v1
    assert v2["history_mean_gain_points"]["per_step"] == GREEDY_PRIORS["dirichlet_a05"]
    json.dumps(v2)  # serializable for the prompt


def test_api_accepts_slm_version_2_and_defaults_to_1() -> None:
    assert GoalRequest(dataset="mnist").slm_version == 1
    assert GoalRequest(dataset="mnist", slm_version=2).slm_version == 2
    with pytest.raises(Exception):
        GoalRequest(dataset="mnist", slm_version=3)


class SweepCluster(FakeCluster):
    """A topology sweep whose reward picks chain while mesh is the most accurate."""

    def results(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = super().results(*args, **kwargs)
        for group in result["groups"]:
            if group.get("kind") == "topology_optimization" and group.get("dimension") == "topology":
                group["selected_configuration"] = {"topology": "chain"}
                group["runs"] = sweep_runs("topology", SWEEP_ACCURACY)
        return result


@pytest.mark.parametrize("version, expected", [(1, "chain"), (2, "mesh")])
def test_measured_topology_follows_the_version(sessions, version, expected) -> None:  # noqa: F811
    cluster = SweepCluster()
    slm = FakeSLM([
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, slm_version=version, target_accuracy=0.999))
    finished = run_until_done(supervisor, run["id"], ticks=120)
    sweep = next(item for item in finished["state"]["experiments"] if item["step"] == "optimize_topology")
    assert sweep["selected_topology"] == expected
    topologies = [a["parameters"]["topology"] for a in cluster.actions if a["action"] == "set_topology"]
    # The measurement after the sweep trains on the topology the version selected.
    assert topologies[-1] == expected
    if version == 2:
        assert sweep["reward_selected"] == "chain"
        tools = slm.calls[0][1]
        topo = next(tool for tool in tools if tool["function"]["name"] == "optimize_topology")
        assert "validation accuracy" in topo["function"]["description"]


def test_campaign_base_v2_arm_runs_the_base_model_with_slm_version_2(monkeypatch) -> None:
    import sys

    from tests.test_decision_policies import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    import slm_compare_campaign as campaign

    calls: list = []
    models: list = []
    monkeypatch.setattr(campaign.paper_campaign, "main", lambda argv: calls.append(argv) or 0)
    monkeypatch.setattr(campaign, "switch_model", models.append)
    campaign.run_arm("fashion_mnist", "dirichlet_a05", 42, "base_v2", 7, "v2")
    campaign.run_arm("fashion_mnist", "dirichlet_a05", 42, "base", 7, "v2")
    assert models == ["qwen3.5:4b", "qwen3.5:4b"]
    assert calls[0][calls[0].index("--decision-policy") + 1] == "slm"
    assert calls[0][calls[0].index("--slm-version") + 1] == "2"
    assert "--slm-version" not in calls[1]
    assert calls[0][calls[0].index("--out") + 1].endswith("slmcmp-fashion_mnist-dirichlet_a05-base_v2-max7-v2.md")
