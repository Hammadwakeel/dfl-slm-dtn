"""SLM Agent, direct configuration (docs/slm-direct-plan.md): the SLM picks whole configurations, no sweeps."""
from __future__ import annotations

import json

from app.routers.supervisor import GoalRequest
from app.services import slm_direct
from app.services.supervisor_policy import (
    ABLATION_STEP,
    config_policy_decision,
    default_goal,
    direct_history,
    direct_space,
    mean_out_degree,
    run_compression,
)
from tests.test_literature_baselines import BASE, FAIR, after_baseline
from tests.test_supervisor import FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions  # noqa: F401

FEMNIST_BASE = {"model_type": "custom", "id": "baseline", "input_shape": [28, 28, 1], "num_classes": 62,
                "parameter_count": 35518, "layers": [{"type": "dense", "units": 62}],
                "training": {"optimizer": "adam", "learning_rate": 0.001, "batch_size": 32}}
CONFIG = {"model": "large", "topology": "exponential", "aggregation": "fedavg", "sync_mode": "sync",
          "lr_factor": 3.0, "batch_size": 32}


def answer(payload: dict) -> dict:
    return {"role": "assistant", "content": "<think>x</think>" + json.dumps(payload), "_model": "qwen3.5:4b"}


def test_large_model_matches_the_nas_architecture_size() -> None:
    # nas-d3-w16x64x64-k5 on FEMNIST had 133,150 parameters; on MNIST 129,770.
    assert slm_direct.large_parameter_count(FEMNIST_BASE) == 133150
    assert slm_direct.large_parameter_count({**FEMNIST_BASE, "num_classes": 10}) == 129770
    arch = slm_direct.large_architecture(FEMNIST_BASE)
    assert [layer["filters"] for layer in arch["layers"] if layer["type"] == "conv2d"] == [16, 64, 64]
    assert arch["layers"][-1]["units"] == 62 and arch["training"] == FEMNIST_BASE["training"]


def test_direct_policy_trains_int8_and_offers_exponential_and_both_models() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct")
    assert run_compression(goal) == {"compression": "int8"}
    legal = direct_space(goal, after_baseline())
    assert "exponential" in legal["topology"] and "mesh" in legal["topology"]
    assert legal["model"] == ("small", "large")


def test_proposal_becomes_one_training_of_the_chosen_model() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct")
    state = after_baseline()
    assert config_policy_decision(goal, state, 600) is None  # the SLM must be asked
    proposal = {"finish": False, "params": CONFIG, "why": "SLM Agent: r"}
    decision = config_policy_decision(goal, state, 600, proposal)
    assert decision.step == ABLATION_STEP and decision.arguments["topology"] == "exponential"
    conv = [layer for layer in decision.arguments["architecture"]["layers"] if layer.get("type") == "conv2d"]
    assert [layer["filters"] for layer in conv] == [16, 64, 64]
    assert decision.arguments["architecture"]["training"]["learning_rate"] == 0.003
    assert decision.arguments["search_params"]["model"] == "large"


def test_finish_is_allowed_after_one_trial_only() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct")
    legal = direct_space(goal, after_baseline())
    defaults = {**CONFIG, "model": "small", "topology": "directed_ring"}
    history = direct_history(goal, after_baseline())
    out = slm_direct.propose(lambda m, t: answer({"action": "finish"}), goal, history, legal, defaults,
                             35518, 133150, mean_out_degree, 0, {})
    assert out["finish"] is False  # trial 1 must train; an illegal reply is repaired to the defaults
    out = slm_direct.propose(lambda m, t: answer({"action": "finish", "reason": "good enough"}), goal, history,
                             legal, defaults, 35518, 133150, mean_out_degree, 1, {})
    assert out["finish"] is True
    decision = config_policy_decision(goal, after_baseline(), 600, out)
    assert decision.step == "finish_workflow"


def test_repeated_configuration_is_asked_again_once() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct")
    state = after_baseline()
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.85,
                                 "search_params": CONFIG, "comm_mb": 48.0})
    replies = [answer({"action": "train", **CONFIG}), answer({"action": "train", **CONFIG, "topology": "mesh"})]
    seen = []

    def model(messages, tools):
        seen.append(messages)
        return replies.pop(0)

    out = slm_direct.propose(model, goal, direct_history(goal, state), direct_space(goal, state), CONFIG,
                             35518, 133150, mean_out_degree, 1, {})
    assert out["calls"] == 2 and out["params"]["topology"] == "mesh"
    assert "already trained" in seen[1][1]["content"]
    assert "trial 1: model=large, topology=exponential" in seen[0][1]["content"] and "48 MB" in seen[0][1]["content"]


def test_router_accepts_slm_direct() -> None:
    assert GoalRequest(dataset="mnist", target_accuracy=0.99, decision_policy="slm_direct").decision_policy == "slm_direct"


def test_direct_run_trains_its_choices_with_int8_and_can_finish_early(sessions) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.model_report = {"architecture": BASE}
    slm = FakeSLM([answer({"action": "train", **CONFIG, "reason": "big model, cheap graph"}),
                   answer({"action": "train", **CONFIG, "topology": "mesh"}),
                   answer({"action": "finish", "reason": "no further gain expected"})])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, decision_policy="slm_direct"))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    assert finished["status"] == "completed" and len(slm.calls) == 3
    experiments = finished["state"]["experiments"]
    assert [item["step"] for item in experiments] == ["baseline_training", ABLATION_STEP, ABLATION_STEP]
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    assert "compression" not in trainings[0] and all(t.get("compression") == "int8" for t in trainings[1:])
    assert [item["search_params"]["topology"] for item in experiments[1:]] == ["exponential", "mesh"]


def test_history_names_what_changed_against_the_best() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct")
    state = after_baseline(0.70)
    for params, accuracy in ((CONFIG, 0.81), ({**CONFIG, "aggregation": "trimmed_mean"}, 0.805)):
        state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": accuracy,
                                     "search_params": params, "comm_mb": 44.0})
    text = slm_direct.state_text(goal, direct_history(goal, state), 35518, 133150, mean_out_degree, 2, {})
    assert "[changed vs best so far: aggregation; -0.0050]" in text and "Best so far: 0.8100." in text


def test_fixed_control_trains_the_slm_agents_first_choice_once() -> None:
    from app.services.supervisor_policy import DIRECT_FIXED_CONFIG

    goal = default_goal(**FAIR, decision_policy="direct_fixed")
    assert run_compression(goal) == {"compression": "int8"}
    state = after_baseline()
    decision = config_policy_decision(goal, state, 600)
    assert decision.step == ABLATION_STEP and decision.arguments["search_params"] == DIRECT_FIXED_CONFIG
    conv = [layer for layer in decision.arguments["architecture"]["layers"] if layer.get("type") == "conv2d"]
    assert [layer["filters"] for layer in conv] == [16, 64, 64]
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.9,
                                 "search_params": DIRECT_FIXED_CONFIG})
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"


def test_random_control_draws_from_the_same_space_without_repeats() -> None:
    goal = default_goal(**FAIR, decision_policy="direct_random")
    assert run_compression(goal) == {"compression": "int8"}
    state = after_baseline()
    first = config_policy_decision(goal, state, 600)
    again = config_policy_decision(goal, after_baseline(), 600)
    assert first.arguments["search_params"] == again.arguments["search_params"]  # seeded
    legal = direct_space(goal, state)
    assert all(first.arguments["search_params"][k] in legal[k] for k in legal)
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.9,
                                 "search_params": first.arguments["search_params"]})
    second = config_policy_decision(goal, state, 600)
    assert second.step == ABLATION_STEP and second.arguments["search_params"] != first.arguments["search_params"]
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.9,
                                 "search_params": second.arguments["search_params"]})
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"  # 2 trials


def test_equal_menu_tpe_searches_the_slm_agents_space_with_the_model() -> None:
    goal = default_goal(**FAIR, decision_policy="direct_tpe")
    assert run_compression(goal) == {"compression": "int8"}
    assert GoalRequest(dataset="mnist", decision_policy="direct_tpe").decision_policy == "direct_tpe"
    state = after_baseline()
    first = config_policy_decision(goal, state, 600)
    again = config_policy_decision(goal, after_baseline(), 600)
    assert first.arguments["search_params"] == again.arguments["search_params"]  # seeded
    legal = direct_space(goal, state)
    assert set(first.arguments["search_params"]) == set(legal)  # the model is searched too
    seen = []
    for _ in range(3):
        decision = config_policy_decision(goal, state, 600)
        assert decision.step == ABLATION_STEP
        params = decision.arguments["search_params"]
        assert all(params[k] in legal[k] for k in legal) and params not in seen
        seen.append(params)
        state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.9,
                                     "search_params": params})
    assert config_policy_decision(goal, state, 600).step == "finish_workflow"  # 3 trials


def test_ablation_config_may_set_its_own_compression() -> None:
    from app.routers.supervisor import AblationConfig

    cfg = AblationConfig(label="without int8", architecture={}, topology="mesh", aggregation="fedavg",
                         sync_mode="semi_sync", compression="none")
    assert cfg.compression == "none"
    assert AblationConfig(label="full", architecture={}, topology="mesh", aggregation="fedavg",
                          sync_mode="semi_sync").compression is None
    assert GoalRequest(dataset="mnist", decision_policy="direct_random").decision_policy == "direct_random"


def test_prompt_states_true_model_sizes_and_allowed_batches_for_cifar10() -> None:
    # CIFAR-10's baseline CNN (324,394 parameters) is bigger than the 3-block "large" CNN (130,570):
    # the prompt must not claim the large model is ~4x bigger, and must list only the allowed batch size.
    assert "4x" not in slm_direct.SYSTEM_PROMPT and "32 or 64" not in slm_direct.SYSTEM_PROMPT
    goal = default_goal(**{**FAIR, "dataset": "cifar10"}, decision_policy="slm_direct")
    state = after_baseline(0.69)
    text = slm_direct.state_text(goal, direct_history(goal, state), 324394, 130570, mean_out_degree, 1, {}, (8,))
    assert "small 324394 parameters, large 130570 parameters (large has 2.5x fewer parameters than small)" in text
    assert "Allowed batch sizes: 8." in text
    text = slm_direct.state_text(goal, direct_history(goal, state), 35518, 133150, mean_out_degree, 1, {}, (32, 64))
    assert "(large has 3.7x the parameters of small)" in text and "Allowed batch sizes: 32, 64." in text


# Plan part M: the SLM Agent without the digital twin's feedback (no measured results, no cluster state).
def test_notwin_prompt_lists_trained_configurations_without_measurements() -> None:
    goal = default_goal(**FAIR, decision_policy="slm_direct_notwin")
    state = after_baseline(0.70)
    state["experiments"].append({"step": ABLATION_STEP, "status": "completed", "validation_accuracy": 0.8123,
                                 "search_params": CONFIG, "comm_mb": 44.0})
    cluster = {"workers_ready": 8, "min_free_mb": 1234}
    with_twin = slm_direct.state_text(goal, direct_history(goal, state), 35518, 133150, mean_out_degree, 2, cluster)
    without = slm_direct.state_text(goal, direct_history(goal, state), 35518, 133150, mean_out_degree, 2, cluster,
                                    twin=False)
    assert "0.8123" in with_twin and "Cluster: 8 workers ready" in with_twin
    for hidden in ("0.8123", "0.7000", "Cluster", "1234", "Measured", "Best so far", "44 MB", "changed vs best"):
        assert hidden not in without
    assert "No measurements are available" in without
    assert "trial 1: model=large, topology=exponential" in without and "- baseline: model=small" in without
    # the static task description (model sizes, per-topology data cost) is the same in both
    assert slm_direct.model_sizes_text(35518, 133150) in without and "Data one trial sends" in without


def test_router_accepts_slm_direct_notwin() -> None:
    goal = GoalRequest(dataset="mnist", target_accuracy=0.99, decision_policy="slm_direct_notwin")
    assert goal.decision_policy == "slm_direct_notwin"


def test_notwin_run_trains_like_the_slm_agent_but_never_shows_results(sessions) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.model_report = {"architecture": BASE}
    slm = FakeSLM([answer({"action": "train", **CONFIG, "reason": "first"}),
                   answer({"action": "train", **CONFIG, "topology": "mesh"}),
                   answer({"action": "finish", "reason": "enough"})])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, decision_policy="slm_direct_notwin"))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    assert finished["status"] == "completed" and len(slm.calls) == 3
    experiments = finished["state"]["experiments"]
    assert [item["search_params"]["topology"] for item in experiments[1:]] == ["exponential", "mesh"]
    trainings = [a["parameters"] for a in cluster.actions if a["action"] == "start_training"]
    assert all(t.get("compression") == "int8" for t in trainings[1:])
    for messages, _tools in slm.calls:
        user = messages[-1]["content"]
        assert "No measurements are available" in user and "Measured" not in user and "Cluster" not in user
    assert slm.calls[0][0][0]["content"] == slm_direct.SYSTEM_PROMPT
