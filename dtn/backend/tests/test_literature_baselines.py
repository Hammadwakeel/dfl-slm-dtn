"""Literature baselines that train whole configurations (FL-MAESTRO rules, TPE, random search)."""

import pytest
from pydantic import ValidationError

from app.routers.supervisor import GoalRequest
from app.services.supervisor_policy import (
    ABLATION_STEP,
    AGGREGATIONS,
    CONFIG_TOPOLOGIES,
    SYNC_MODES,
    config_policy_decision,
    config_space,
    default_goal,
    maestro_rule_epochs,
    maestro_rule_topology,
    new_state,
    resource_aware_config,
    rule_decision,
)
from tests.test_supervisor import CNN_LAYERS, FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions  # noqa: F401

FAIR = dict(target_accuracy=0.999, max_experiments=7, measure_each_step=True, dataset_split="dirichlet_a05")
BASE = {"model_type": "custom", "id": "baseline", "layers": CNN_LAYERS,
        "training": {"optimizer": "adam", "learning_rate": 0.001, "batch_size": 32}}


def after_baseline(accuracy: float = 0.8) -> dict:
    state = new_state()
    state["completed_steps"] = ["prepare_data", "initial_model", "baseline_training"]
    state["baseline_architecture"] = BASE
    state["best"] = {"validation_accuracy": accuracy}
    state["experiments"] = [{"step": "baseline_training", "status": "completed", "validation_accuracy": accuracy}]
    return state


def trained(state: dict, decision, accuracy: float) -> None:
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": accuracy,
                                 "search_params": decision.arguments["search_params"]})


# ------------------------------------------------------------------ FL-MAESTRO port
@pytest.mark.parametrize(("mbps", "can_aggregate", "expected"), [
    (20.0, True, "star"), (5.0, True, "star"), (4.9, True, "hierarchical"),
    (2.9, True, "hierarchical"), (2.9, False, "ring"), (4.0, False, "star"),
])
def test_maestro_topology_rule_matches_their_code(mbps, can_aggregate, expected) -> None:
    assert maestro_rule_topology(mbps, can_aggregate) == expected


def test_maestro_epochs_follow_their_battery_tiers() -> None:
    assert [maestro_rule_epochs(b, 5) for b in (0.2, 0.5, 1.0)] == [2, 4, 5]
    assert maestro_rule_epochs(1.0, 3) == 3


def test_resource_aware_on_mains_power_keeps_the_common_budget() -> None:
    config = resource_aware_config(1.0, 40.0, 5)
    assert config == {"topology": "star", "local_epochs": 5, "compression": 1.0}
    assert resource_aware_config(0.2, 4.0, 5) == {"topology": "star", "local_epochs": 2, "compression": 0.4}


@pytest.mark.parametrize(("mbps", "topology"), [(40.0, "star"), (4.0, "star"), (2.0, "star")])
def test_maestro_policy_trains_one_mapped_configuration_then_finishes(mbps, topology) -> None:
    goal = default_goal(**FAIR, decision_policy="maestro_rules", link_bandwidth_mbps=mbps, local_epochs=3)
    state = after_baseline()
    decision = config_policy_decision(goal, state, 600)
    assert decision.step == ABLATION_STEP and decision.source == "policy_maestro_rules"
    args = decision.arguments
    assert (args["topology"], args["aggregation"], args["sync_mode"], args["local_epochs"]) == (topology, "fedavg", "sync", 3)
    assert args["architecture"]["training"] == BASE["training"]
    trained(state, decision, 0.82)
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"


def test_maestro_without_measured_bandwidth_is_rejected() -> None:
    with pytest.raises(ValueError, match="link_bandwidth_mbps"):
        config_policy_decision(default_goal(**FAIR, decision_policy="maestro_rules"), after_baseline(), 600)
    with pytest.raises(ValidationError, match="link_bandwidth_mbps"):
        GoalRequest(dataset="mnist", decision_policy="maestro_rules")
    assert GoalRequest(dataset="mnist", decision_policy="maestro_rules", link_bandwidth_mbps=30).model_dump()["link_bandwidth_mbps"] == 30


# ------------------------------------------------------------------ TPE and random search
@pytest.mark.parametrize("policy", ["bo_tpe", "config_random"])
def test_search_trains_three_new_configurations_in_the_space_and_is_deterministic(policy) -> None:
    goal = default_goal(**FAIR, decision_policy=policy, seed=42)
    space = config_space(goal, after_baseline())
    runs = []
    for _ in range(2):
        state, seen = after_baseline(), []
        for accuracy in (0.83, 0.79, 0.85):
            decision = config_policy_decision(goal, state, 600)
            assert decision.step == ABLATION_STEP
            params = decision.arguments["search_params"]
            assert all(params[name] in values for name, values in space.items())
            assert decision.arguments["architecture"]["training"]["batch_size"] == params["batch_size"]
            seen.append(tuple(params.values()))
            trained(state, decision, accuracy)
        assert config_policy_decision(goal, state, 600).step == "finish_workflow"
        runs.append(seen)
    assert runs[0] == runs[1]  # a backend restart replays the same proposals
    baseline = (goal["topology"], goal["aggregation"], goal["sync_mode"], 1.0, 32)
    assert len(set(runs[0])) == 3 and baseline not in runs[0]


def test_search_space_is_what_the_slm_arm_can_reach() -> None:
    space = config_space(default_goal(**FAIR, decision_policy="bo_tpe"), after_baseline())
    assert space["topology"] == CONFIG_TOPOLOGIES and "learned" not in space["topology"]
    assert space["aggregation"] == AGGREGATIONS and space["sync_mode"] == SYNC_MODES
    assert space["lr_factor"] == (0.3, 1.0, 3.0) and space["batch_size"] == (32, 64)
    cifar = config_space(default_goal(**FAIR, decision_policy="bo_tpe", dataset="cifar10"), after_baseline())
    assert cifar["batch_size"] == (32,)


def test_random_search_differs_across_seeds() -> None:
    picks = {
        tuple(config_policy_decision(default_goal(**FAIR, decision_policy="config_random", seed=s), after_baseline(), 600)
              .arguments["search_params"].values())
        for s in range(10)
    }
    assert len(picks) >= 5


def test_search_stops_after_two_failed_trainings_and_when_time_is_up() -> None:
    goal = default_goal(**FAIR, decision_policy="bo_tpe")
    state = after_baseline()
    assert config_policy_decision(goal, state, 0).step == "finish_workflow"
    state["experiments"] += [{"step": ABLATION_STEP, "status": "failed"}] * 2
    decision = config_policy_decision(goal, state, 600)
    assert decision.step == "finish_workflow" and decision.arguments["outcome"] == "blocked"


def test_config_policies_never_prune_even_at_the_target() -> None:
    state = after_baseline(0.999)
    for policy in ("bo_tpe", "config_random"):
        decision = rule_decision(default_goal(**FAIR, decision_policy=policy), state, 600)
        assert decision is not None and decision.step == ABLATION_STEP


@pytest.mark.parametrize("policy", ["bo_tpe", "maestro_rules"])
def test_config_policy_run_trains_with_the_common_budget_and_never_calls_the_slm(sessions, policy) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.model_report = {"architecture": BASE}
    slm = FakeSLM([])
    supervisor = make_supervisor(sessions, cluster, slm)
    extra = {"link_bandwidth_mbps": 30.0} if policy == "maestro_rules" else {}
    run = supervisor.create_run(default_goal(**FAIR, decision_policy=policy, **extra))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    assert finished["status"] == "completed" and slm.calls == []
    experiments = finished["state"]["experiments"]
    trials = 3 if policy == "bo_tpe" else 1
    assert [item["step"] for item in experiments] == ["baseline_training"] + [ABLATION_STEP] * trials
    assert all(isinstance(item.get("search_params"), dict) for item in experiments[1:])
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    assert all(p["rounds"] == 10 and p["epochs"] == 5 for p in trainings)
    assert not any(a["action"] in {"enable_nas", "optimize_topology"} for a in cluster.actions)
    assert finished["state"]["counters"]["policy_decisions"] >= trials


# ------------------------------------------------------------------ campaign scripts
def test_campaign_passes_the_measured_bandwidth_only_to_maestro(monkeypatch) -> None:
    import sys

    from tests.test_decision_policies import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    import slm_compare_campaign as campaign

    calls: list = []
    monkeypatch.setattr(campaign.paper_campaign, "main", lambda argv: calls.append(argv) or 0)
    campaign.run_arm("mnist", "dirichlet_a05", 17, "maestro_rules", 7, "", 42.5)
    campaign.run_arm("mnist", "dirichlet_a05", 17, "bo_tpe", 7, "", 42.5)
    assert calls[0][calls[0].index("--link-bandwidth-mbps") + 1] == "42.5"
    assert calls[0][calls[0].index("--decision-policy") + 1] == "maestro_rules"
    assert "--link-bandwidth-mbps" not in calls[1]
    with pytest.raises(SystemExit):
        campaign.main(["--arms", "maestro_rules"])


def test_evidence_scores_a_literature_baseline_by_its_validation_selected_trial() -> None:
    import sys

    from tests.test_decision_policies import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    from evidence_runs import fair_final

    run = {"steps": [
        {"step": "baseline_training", "status": "completed", "validation_accuracy": 0.80, "test_accuracy": 0.79},
        {"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.86, "test_accuracy": 0.84,
         "measures": "bo_tpe 1"},
        {"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.83, "test_accuracy": 0.88},
    ]}
    assert fair_final(run)["test"] == 0.84  # chosen by validation, never by test
