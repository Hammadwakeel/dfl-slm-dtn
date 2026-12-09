"""Cost-aware SLM agent (docs/cost-aware-plan.md): same SLM and tools, cost in the objective."""
from __future__ import annotations

from typing import Any

import pytest

from app.services.supervisor_policy import (
    COST_AWARE_NAS_FEDERATED_ROUNDS,
    NAS_FEDERATED_ROUNDS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_COST_AWARE,
    allowed_steps,
    decision_messages,
    default_goal,
    group_traffic,
    mean_out_degree,
    nas_parameters,
    new_state,
    prompt_state,
    step_cost_estimates,
    summarize_group,
)
from tests.test_supervisor import FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions, tool_call  # noqa: F401
from tests.test_sweep_selection import sweep_runs

FAIR = dict(measure_each_step=True, max_experiments=7, dataset_split="dirichlet_a05", target_accuracy=0.999)
BASELINE = {"id": "seed-baseline", "model_type": "custom", "dataset_name": "mnist", "parameter_count": 32794}


def _state_after_baseline() -> dict[str, Any]:
    state = new_state()
    state["baseline_architecture"] = BASELINE
    state["completed_steps"] = ["baseline_training"]
    state["experiments"] = [{
        "step": "baseline_training", "kind": "decentralized", "status": "completed", "validation_accuracy": 0.9,
        "rounds_completed": 5, "comm_mb": 5.2, "started_at": "2026-12-09T10:00:00+00:00",
        "completed_at": "2026-12-09T10:05:00+00:00",
    }]
    state["best"] = {"validation_accuracy": 0.9, "group_id": "g0", "mb_per_round": 1.05}
    return state


def test_fair_mode_forces_every_search_step_but_the_cost_aware_agent_may_finish_early() -> None:
    state = _state_after_baseline()
    assert "finish_workflow" not in allowed_steps(default_goal(**FAIR), state)
    assert "finish_workflow" in allowed_steps(default_goal(**FAIR, cost_aware=True), state)


def test_cost_aware_nas_checks_finalists_with_fewer_rounds() -> None:
    state = _state_after_baseline()
    assert nas_parameters(default_goal(**FAIR), state)["federated_rounds"] == NAS_FEDERATED_ROUNDS
    assert nas_parameters(default_goal(**FAIR, cost_aware=True), state)["federated_rounds"] == COST_AWARE_NAS_FEDERATED_ROUNDS


def test_cost_aware_prompt_shows_spent_cost_and_step_estimates() -> None:
    state = _state_after_baseline()
    plain = prompt_state(default_goal(**FAIR), state, {"workers_ready": 8}, 300)
    assert "cost" not in plain and decision_messages(plain)[0]["content"].startswith(SYSTEM_PROMPT)
    costed = prompt_state(default_goal(**FAIR, cost_aware=True), state, {"workers_ready": 8}, 300)
    assert costed["cost"]["spent_comm_mb"] == pytest.approx(5.2)
    assert costed["cost"]["spent_minutes"] == pytest.approx(5.0)
    estimates = costed["cost"]["step_estimates"]
    assert {"run_nas", "optimize_topology", "run_hpo"} <= set(estimates)
    # HPO exchanges nothing but its measurement; a topology sweep may end on a mesh.
    assert estimates["run_hpo"]["comm_mb"] < estimates["optimize_topology"]["comm_mb"]
    assert decision_messages(costed)[0]["content"].startswith(SYSTEM_PROMPT_COST_AWARE)
    assert len(decision_messages(costed)[0]["content"]) < 3000


def test_step_estimates_scale_with_the_graph_degree() -> None:
    state = _state_after_baseline()
    goal = default_goal(**FAIR, cost_aware=True, rounds=5)
    ring = step_cost_estimates(goal, state)["run_hpo"]["comm_mb"]
    state["selected_topology"] = "mesh"
    mesh = step_cost_estimates(goal, state)["run_hpo"]["comm_mb"]
    assert mesh == pytest.approx(7 * ring, rel=0.03)  # estimates are rounded to 0.1 MB
    # 5 rounds x 8 workers x 1 send x 0.033 MB (int8) on the directed ring.
    assert ring == pytest.approx(5 * 8 * 32794 * 1 / 1e6, abs=0.1)  # int8: 1 byte per parameter
    assert mean_out_degree("star") == pytest.approx(1.75) and mean_out_degree("mesh") == 7


def test_group_traffic_sums_every_run_and_round() -> None:
    group = {"kind": "decentralized", "runs": [{"rounds": [
        {"workers": {"w1": {"bytes_sent": 1_000_000}, "w2": {"bytes_sent": 3_000_000}}},
        {"workers": {"w1": {"bytes_sent": 2_000_000}, "w2": {"bytes_sent": 2_000_000}}},
    ]}]}
    assert group_traffic(group) == {"comm_mb": 8.0, "mb_per_round": 4.0}
    assert group_traffic({"kind": "hyperparameter_search"}) is None
    summary = summarize_group({**group, "group_id": "g", "status": "completed"})
    assert summary["comm_mb"] == 8.0 and summary["mb_per_round"] == 4.0


class NearTieTopologyCluster(FakeCluster):
    """Mesh is most accurate, but the bidirectional ring is within the 0.005 tolerance."""

    def results(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = super().results(*args, **kwargs)
        for group in result["groups"]:
            if group.get("kind") == "topology_optimization" and group.get("dimension") == "topology":
                group["selected_configuration"] = {"topology": "mesh"}
                group["runs"] = sweep_runs("topology", {
                    "directed_ring": 0.950, "bidirectional_ring": 0.983, "mesh": 0.986, "chain": 0.960, "star": 0.940,
                })
        return result


@pytest.mark.parametrize("cost_aware, expected", [(False, "mesh"), (True, "bidirectional_ring")])
def test_a_near_tie_goes_to_the_cheaper_graph_only_for_the_cost_aware_agent(sessions, cost_aware, expected) -> None:  # noqa: F811
    cluster = NearTieTopologyCluster()
    slm = FakeSLM([
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, cost_aware=cost_aware))
    finished = run_until_done(supervisor, run["id"], ticks=160)
    sweep = next(item for item in finished["state"]["experiments"] if item["step"] == "optimize_topology")
    assert sweep["selected_topology"] == expected
    sweep_action = next(a for a in cluster.actions if a["action"] == "optimize_topology")
    assert sweep_action["parameters"]["rounds"] == (2 if cost_aware else 4)


def test_a_costlier_change_needs_a_real_gain(sessions) -> None:  # noqa: F811
    supervisor = make_supervisor(sessions, FakeCluster(), FakeSLM([]))
    goal = default_goal(**FAIR, cost_aware=True)
    for accuracy, traffic, kept in ((0.903, 7.0, False), (0.906, 7.0, True), (0.897, 1.05, True)):
        state = _state_after_baseline()
        state["pending_revert"] = {"step": "optimize_topology", "selected_topology": None}
        state["selected_topology"] = "mesh"
        summary = {"validation_accuracy": accuracy, "mb_per_round": traffic}
        supervisor._event = lambda *args, **kwargs: None  # type: ignore[method-assign]
        supervisor._accept_or_revert("run", goal, state, summary)
        assert summary["accepted"] is kept
        assert state["selected_topology"] == ("mesh" if kept else None)


def test_the_cost_aware_agent_skips_the_aggregation_sweep_on_a_complete_graph() -> None:
    state = _state_after_baseline()
    state["selected_topology"] = "mesh"
    assert "optimize_aggregation" in allowed_steps(default_goal(**FAIR), state)
    assert "optimize_aggregation" not in allowed_steps(default_goal(**FAIR, cost_aware=True), state)
    state["selected_topology"] = "bidirectional_ring"
    assert "optimize_aggregation" in allowed_steps(default_goal(**FAIR, cost_aware=True), state)


def test_cost_aware_trainings_send_int8_and_sweep_the_exponential_graph(sessions) -> None:  # noqa: F811
    cluster = NearTieTopologyCluster()
    slm = FakeSLM([
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, cost_aware=True))
    run_until_done(supervisor, run["id"], ticks=160)
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    # The baseline stays float32 (the reference every arm shares); every later training is int8.
    assert "compression" not in trainings[0]
    assert trainings[1:] and all(t["compression"] == "int8" for t in trainings[1:])
    sweep = next(a["parameters"] for a in cluster.actions if a["action"] == "optimize_topology")
    assert sweep["compression"] == "int8" and "exponential" in sweep["topologies"]
    assert mean_out_degree("exponential") == 3


def test_plain_runs_send_float32_and_sweep_the_five_fixed_graphs(sessions) -> None:  # noqa: F811
    cluster = NearTieTopologyCluster()
    slm = FakeSLM([
        tool_call("optimize_topology", {}, "Compare peer topologies."),
        tool_call("finish_workflow", {"outcome": "no_worthwhile_action", "summary": "Done."}, "Done."),
    ])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR))
    run_until_done(supervisor, run["id"], ticks=160)
    assert all("compression" not in a["parameters"] for a in cluster.actions if a["action"] in {"start_training", "optimize_topology"})
    sweep = next(a["parameters"] for a in cluster.actions if a["action"] == "optimize_topology")
    assert "topologies" not in sweep
    assert "compression" not in nas_parameters(default_goal(**FAIR), _state_after_baseline())
    assert nas_parameters(default_goal(**FAIR, cost_aware=True), _state_after_baseline())["compression"] == "int8"
