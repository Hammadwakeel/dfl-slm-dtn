"""Literature baselines that train whole configurations (FL-MAESTRO rules, TPE, random search)."""

import pytest
from pydantic import ValidationError

from app.routers.supervisor import GoalRequest
from app.services.autonomy import validate_action
from app.services.supervisor_policy import (
    ABLATION_STEP,
    CONFIG_POLICIES,
    hyperband_schedule,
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
    # Same budget as every arm: 2 more trainings tune lr x batch with the structure fixed.
    for accuracy in (0.81, 0.83):
        decision = config_policy_decision(goal, state, 600)
        params = decision.arguments["search_params"]
        assert (params["topology"], params["aggregation"], params["sync_mode"]) == (topology, "fedavg", "sync")
        assert decision.arguments["local_epochs"] == 3
        trained(state, decision, accuracy)
    tried = [tuple(item["search_params"].values()) for item in state["experiments"][1:]]
    assert len(set(tried)) == 3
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


@pytest.mark.parametrize("policy", ["bo_tpe", "maestro_rules", "fedprox", "topo_ring", "hyperband"])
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
    trials = len(hyperband_schedule(10)) if policy == "hyperband" else 3
    assert [item["step"] for item in experiments] == ["baseline_training"] + [ABLATION_STEP] * trials
    assert all(isinstance(item.get("search_params"), dict) for item in experiments[1:])
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    expected_rounds = [10] + (hyperband_schedule(10) if policy == "hyperband" else [10] * trials)
    assert [p["rounds"] for p in trainings] == expected_rounds and all(p["epochs"] == 5 for p in trainings)
    assert not any(a["action"] in {"enable_nas", "optimize_topology"} for a in cluster.actions)
    assert finished["state"]["counters"]["policy_decisions"] >= trials
    # Every action must pass the dispatcher's JSON schema: FedProx's proximal_mu was once
    # rejected there on the cluster while the fake cluster accepted it.
    for action in cluster.actions:
        validate_action(action)
    if policy == "fedprox":
        sent = [a["parameters"]["architecture"]["training"].get("proximal_mu")
                for a in cluster.actions
                if a["action"] == "start_training" and "architecture" in a["parameters"]]
        assert sent and all(mu in (0.001, 0.01, 0.1, 1.0) for mu in sent)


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


# ------------------------------------------------------------------ literature topologies
@pytest.mark.parametrize(("policy", "topology"), [("topo_ring", "bidirectional_ring"), ("topo_complete", "mesh")])
def test_literature_topology_trains_its_graph_first_then_tunes_lr_and_batch(policy, topology) -> None:
    goal = default_goal(**FAIR, decision_policy=policy)
    state = after_baseline()
    for index, accuracy in enumerate((0.81, 0.84, 0.80)):
        decision = config_policy_decision(goal, state, 600)
        params = decision.arguments["search_params"]
        assert (params["topology"], params["aggregation"], params["sync_mode"]) == (topology, "uniform", "sync")
        if index == 0:
            assert (params["lr_factor"], params["batch_size"]) == (1.0, 32)
        trained(state, decision, accuracy)
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"


# ------------------------------------------------------------------ Hyperband
@pytest.mark.parametrize("rounds", [5, 10, 15, 20])
def test_hyperband_fits_the_budget_of_three_full_trainings(rounds) -> None:
    schedule = hyperband_schedule(rounds)
    assert len(schedule) == 9 and schedule[-1] == rounds
    assert sum(schedule) <= 3 * rounds


def test_hyperband_promotes_the_best_by_validation_and_only_the_last_is_full_budget() -> None:
    goal = default_goal(**FAIR, decision_policy="hyperband", rounds=10)
    state = after_baseline()
    first = [0.70, 0.75, 0.60, 0.74, 0.50, 0.65]
    for accuracy in first:
        decision = config_policy_decision(goal, state, 600)
        assert decision.arguments["rounds"] == 2 and decision.arguments["search_params"]["full_budget"] is False
        trained(state, decision, accuracy)
    rung0 = [item["search_params"] for item in state["experiments"][1:]]
    assert len({tuple(p[k] for k in ("topology", "aggregation", "sync_mode", "lr_factor", "batch_size")) for p in rung0}) == 6
    promoted = []
    for accuracy in (0.78, 0.80):
        decision = config_policy_decision(goal, state, 600)
        assert decision.arguments["rounds"] == 4
        promoted.append(decision.arguments["topology"] + decision.arguments["aggregation"])
        trained(state, decision, accuracy)
    assert promoted == [rung0[1]["topology"] + rung0[1]["aggregation"], rung0[3]["topology"] + rung0[3]["aggregation"]]
    final = config_policy_decision(goal, state, 600)
    assert final.arguments["rounds"] == 10 and final.arguments["search_params"]["full_budget"] is True
    assert final.arguments["topology"] == rung0[3]["topology"]  # 0.80 beat 0.78 in rung 1
    trained(state, final, 0.85)
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"


def test_evidence_never_selects_a_low_fidelity_hyperband_trial() -> None:
    import sys

    from tests.test_decision_policies import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    from evidence_runs import fair_final

    run = {"steps": [
        {"step": "baseline_training", "status": "completed", "validation_accuracy": 0.80, "test_accuracy": 0.79},
        {"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.90, "test_accuracy": 0.90,
         "search_params": {"full_budget": False}},
        {"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.85, "test_accuracy": 0.84,
         "search_params": {"full_budget": True}},
    ]}
    assert fair_final(run)["test"] == 0.84


@pytest.mark.parametrize("policy", CONFIG_POLICIES)
def test_every_literature_arm_is_accepted_by_the_api(policy) -> None:
    extra = {"link_bandwidth_mbps": 30} if policy == "maestro_rules" else {}
    assert GoalRequest(dataset="mnist", decision_policy=policy, **extra).model_dump()["decision_policy"] == policy


# ------------------------------------------------------------------ FL-MAESTRO multi-agent LLM
import json as _json  # noqa: E402

from app.services import maestro_agents  # noqa: E402


def reply(payload: dict) -> dict:
    return {"role": "assistant", "content": "Here: " + _json.dumps(payload), "_model": "qwen3.5:4b"}


AGREE = [
    reply({"proposed_topology": "mesh", "confidence": 0.7, "expected_accuracy_delta": 0.02}),
    reply({"proposed_aggregation_scheme": "data_size", "confidence": 0.6, "expected_accuracy_delta": 0.01}),
    reply({"proposed_sync_mode": "sync", "proposed_lr_factor": 3, "proposed_batch_size": 64, "confidence": 0.5,
           "expected_accuracy_delta": 0.01}),
]


def test_agents_stop_early_when_specialists_agree_and_the_validator_repairs_illegal_values() -> None:
    calls: list = []

    def model(messages, tools):
        calls.append((messages, tools))
        return [*AGREE, reply({"topology": "hypercube", "aggregation_scheme": "data_size", "sync_mode": "sync",
                               "lr_factor": 3.0, "batch_size": 64, "reasoning": "mesh mixes fastest"})][len(calls) - 1]

    goal = default_goal(**FAIR, decision_policy="maestro_llm")
    state = after_baseline()
    space = config_space(goal, state)
    out = maestro_agents.propose(model, goal, [({"topology": "directed_ring", "aggregation": "fedavg",
                                                 "sync_mode": "semi_sync", "lr_factor": 1.0, "batch_size": 32}, 0.8)],
                                 space, {"topology": "star", "aggregation": "fedavg", "sync_mode": "sync",
                                         "lr_factor": 1.0, "batch_size": 32}, {"workers_ready": 8, "min_free_mb": 900}, 0, 3)
    assert out["calls"] == 4 and out["debate_rounds"] == 1  # one topology proposed -> no revision
    # The illegal coordinator topology falls back to the TopologyAgent (dimension owner).
    assert out["params"] == {"topology": "mesh", "aggregation": "fedavg", "sync_mode": "sync", "lr_factor": 3.0, "batch_size": 64}
    assert out["repairs"] == ["topology: 'hypercube' -> 'mesh'"]
    assert all(tools is None for _, tools in calls)  # JSON agents, no tool calling
    assert "baseline: topology=directed_ring" in calls[0][0][1]["content"]
    assert "Mbps" not in calls[0][0][1]["content"]  # same telemetry as the SLM arm: no bandwidth


def test_agents_revise_once_when_topologies_disagree() -> None:
    replies = [
        reply({"proposed_topology": "mesh"}), reply({"proposed_topology": "star", "proposed_aggregation_scheme": "uniform"}),
        reply({"proposed_sync_mode": "async"}),
        reply({"proposed_topology": "mesh"}), reply({"proposed_aggregation_scheme": "uniform"}), reply({"proposed_sync_mode": "sync"}),
        reply({"topology": "mesh", "aggregation_scheme": "uniform", "sync_mode": "sync", "lr_factor": 1, "batch_size": 32}),
    ]
    seen: list = []

    def model(messages, tools):
        seen.append(messages)
        return replies.pop(0)

    goal = default_goal(**FAIR, decision_policy="maestro_llm")
    space = config_space(goal, after_baseline())
    out = maestro_agents.propose(model, goal, [], space, {"topology": "star", "aggregation": "fedavg", "sync_mode": "sync",
                                                         "lr_factor": 1.0, "batch_size": 32}, {}, 1, 3)
    assert out["calls"] == 7 and out["debate_rounds"] == 2
    assert "Other specialists' proposals" in seen[3][1]["content"]
    assert out["params"]["aggregation"] == "uniform" and out["params"]["lr_factor"] == 1.0


def test_maestro_llm_run_uses_three_trainings_on_the_same_model(sessions) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.model_report = {"architecture": BASE}
    configs = [("mesh", "data_size", "sync", 1.0, 32), ("star", "uniform", "sync", 3.0, 64), ("chain", "metropolis", "async", 0.3, 32)]
    replies = []
    for topology, aggregation, sync, lr, batch in configs:
        replies += [reply({"proposed_topology": topology}), reply({"proposed_aggregation_scheme": aggregation}),
                    reply({"proposed_sync_mode": sync}),
                    reply({"topology": topology, "aggregation_scheme": aggregation, "sync_mode": sync,
                           "lr_factor": lr, "batch_size": batch, "reasoning": "r"})]
    slm = FakeSLM(replies)
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, decision_policy="maestro_llm"))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    assert finished["status"] == "completed" and len(slm.calls) == 12
    experiments = finished["state"]["experiments"]
    assert [item["step"] for item in experiments] == ["baseline_training"] + [ABLATION_STEP] * 3
    assert [item["search_params"]["topology"] for item in experiments[1:]] == ["mesh", "star", "chain"]
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    assert all(p["rounds"] == 10 and p["epochs"] == 5 for p in trainings)
    assert [t["calls"] for t in finished["state"]["maestro_trace"]] == [4, 4, 4]


def test_maestro_llm_falls_back_to_their_safe_default_when_the_model_is_down(sessions) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.model_report = {"architecture": BASE}
    supervisor = make_supervisor(sessions, cluster, FakeSLM([]))
    run = supervisor.create_run(default_goal(**FAIR, decision_policy="maestro_llm"))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    first = finished["state"]["experiments"][1]["search_params"]
    assert (first["topology"], first["aggregation"], first["sync_mode"]) == ("star", "fedavg", "sync")
    assert finished["state"]["counters"]["fallback_decisions"] >= 1


# ------------------------------------------------------------------ FedProx
def test_fedprox_keeps_the_baseline_structure_starts_at_mu_001_then_tunes_mu_lr_batch() -> None:
    goal = default_goal(**FAIR, decision_policy="fedprox")
    state = after_baseline()
    seen = []
    for accuracy in (0.82, 0.81, 0.83):
        decision = config_policy_decision(goal, state, 600)
        params = decision.arguments["search_params"]
        assert (params["topology"], params["aggregation"], params["sync_mode"]) == (
            goal["topology"], goal["aggregation"], goal["sync_mode"])
        assert decision.arguments["architecture"]["training"]["proximal_mu"] == params["proximal_mu"]
        assert params["proximal_mu"] in (0.001, 0.01, 0.1, 1.0)
        seen.append(tuple(params.values()))
        trained(state, decision, accuracy)
    assert seen[0][-1] == 0.01 and len(set(seen)) == 3
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"


def test_other_arms_never_send_a_proximal_term() -> None:
    for policy in ("bo_tpe", "topo_ring", "config_random"):
        decision = config_policy_decision(default_goal(**FAIR, decision_policy=policy), after_baseline(), 600)
        assert "proximal_mu" not in decision.arguments["architecture"]["training"]


def test_evidence_never_scores_a_run_by_another_model_when_the_selected_one_has_no_test() -> None:
    import sys

    from tests.test_decision_policies import SCRIPTS

    sys.path.insert(0, str(SCRIPTS))
    from evidence_runs import fair_final

    run = {"steps": [
        {"step": "baseline_training", "status": "completed", "validation_accuracy": 0.70, "test_accuracy": 0.69},
        {"step": "measure_step", "status": "completed", "validation_accuracy": 0.82, "test_accuracy": None},
    ]}
    assert fair_final(run)["test"] is None
