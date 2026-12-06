"""Non-SLM baseline decision policies (fixed sequence, seeded random, expert rules)."""

import sys
from pathlib import Path

import pytest

import json

from app.services.supervisor_policy import (
    FIXED_ORDER,
    GREEDY_PRIORS,
    rule_decision,
    SEARCH_STEPS,
    allowed_steps,
    default_goal,
    last_measured_gain,
    new_state,
    policy_decision,
)
from tests.test_supervisor import CNN_LAYERS, NAS_ARCHITECTURE, FakeCluster, FakeSLM, make_supervisor, run_until_done, sessions  # noqa: F401

FAIR = dict(target_accuracy=0.999, max_experiments=7, measure_each_step=True, dataset_split="dirichlet_a05")
MEASURED = {"run_nas", "run_hpo", "optimize_topology", "optimize_aggregation", "optimize_sync"}


def after_baseline(accuracy: float = 0.8) -> dict:
    state = new_state()
    state["completed_steps"] = ["prepare_data", "initial_model", "baseline_training"]
    state["best"] = {"validation_accuracy": accuracy}
    state["experiments"] = [{"step": "baseline_training", "validation_accuracy": accuracy}]
    return state


def measured(state: dict, step: str, accuracy: float) -> None:
    state["completed_steps"].append(step)
    state["experiments"] += [{"step": step}, {"step": "measure_step", "measures": step, "validation_accuracy": accuracy}]


# ------------------------------------------------------------------ fixed
def test_fixed_policy_follows_the_system_default_order() -> None:
    goal = default_goal(**FAIR, decision_policy="fixed")
    state = after_baseline()
    first = policy_decision(goal, state)
    assert first.source == "policy_fixed" and first.step == "run_nas"
    measured(state, "run_nas", 0.81)
    # HPO needs a custom architecture, which this state lacks, so the next default step runs.
    assert policy_decision(goal, state).step == [s for s in FIXED_ORDER if s not in {"run_nas", "run_hpo"}][0]


# ------------------------------------------------------------------ random
def test_random_policy_is_reproducible_and_picks_only_search_steps() -> None:
    goal = default_goal(**FAIR, decision_policy="random", seed=42, dataset="cifar10")
    state = after_baseline()
    first = policy_decision(goal, state)
    assert first.step == policy_decision(goal, state).step
    assert first.step in SEARCH_STEPS and first.step in allowed_steps(goal, state)
    picks = {policy_decision(default_goal(**FAIR, decision_policy="random", seed=s), state).step for s in range(30)}
    assert len(picks) > 2  # not a disguised fixed order


def test_random_sequences_differ_across_datasets_with_the_same_seed() -> None:
    state = after_baseline()
    firsts = {
        policy_decision(default_goal(**FAIR, decision_policy="random", seed=seed, dataset=ds), state).step
        for ds in ("mnist", "fashion_mnist", "femnist", "cifar10")
        for seed in (17, 42, 2026)
    }
    assert len(firsts) > 2


# ------------------------------------------------------------------ rules
def test_rules_start_from_the_data_distribution() -> None:
    state = after_baseline()
    assert policy_decision(default_goal(**FAIR, decision_policy="rules"), state).step == "optimize_topology"
    iid = {**FAIR, "dataset_split": "stratified"}
    assert policy_decision(default_goal(**iid, decision_policy="rules"), state).step == "run_nas"


def test_rules_react_to_the_measured_gain() -> None:
    goal = default_goal(**FAIR, decision_policy="rules")
    helped = after_baseline(0.80)
    measured(helped, "optimize_topology", 0.85)  # +5 points: stay with communication
    step, gain = last_measured_gain(helped)
    assert step == "optimize_topology" and gain == pytest.approx(0.05)
    assert policy_decision(goal, helped).step == "optimize_aggregation"
    flat = after_baseline(0.80)
    measured(flat, "optimize_topology", 0.803)  # +0.3 points: switch to the model
    assert policy_decision(goal, flat).step == "run_nas"


# ------------------------------------------------------------------ budget and end state
def test_policy_finishes_when_nothing_is_left() -> None:
    goal = default_goal(**{**FAIR, "max_experiments": 1}, decision_policy="fixed")
    assert policy_decision(goal, after_baseline()).step == "finish_workflow"


def test_fair_mode_never_starts_a_measured_step_it_cannot_measure() -> None:
    goal = default_goal(**FAIR)
    state = after_baseline()
    state["experiments"] += [{"step": "learn_topology"}] + [{"step": "run_nas"}, {"step": "measure_step"}] * 2
    assert not MEASURED & set(allowed_steps(goal, state))  # 6 of 7 used


def test_measured_steps_stay_allowed_with_two_experiments_left() -> None:
    goal = default_goal(**FAIR)
    state = after_baseline()
    state["experiments"] += [{"step": "run_nas"}, {"step": "measure_step"}] * 2  # 5 of 7 used
    assert {"optimize_topology", "optimize_aggregation", "optimize_sync"} <= set(allowed_steps(goal, state))


def test_policies_finish_instead_of_pruning() -> None:
    goal = default_goal(**FAIR, decision_policy="random")
    state = after_baseline()
    state["completed_steps"].append("learn_topology")
    state["experiments"] += [{"step": "learn_topology"}] + [{"step": "run_nas"}, {"step": "measure_step"}] * 2
    assert policy_decision(goal, state).step == "finish_workflow"


@pytest.mark.parametrize("policy", ["fixed", "random", "rules", "greedy"])
def test_policy_run_never_calls_the_slm(sessions, policy) -> None:  # noqa: F811
    cluster = FakeCluster()
    cluster.nas_architecture = {**NAS_ARCHITECTURE, "id": "nas-cnn", "layers": CNN_LAYERS}
    slm = FakeSLM([])
    supervisor = make_supervisor(sessions, cluster, slm)
    run = supervisor.create_run(default_goal(**FAIR, decision_policy=policy))

    finished = run_until_done(supervisor, run["id"], ticks=300)

    assert finished["status"] == "completed"
    assert slm.calls == []
    # The policy is stored with the run, so a backend restart keeps using it.
    assert supervisor.get_run(run["id"])["goal"]["decision_policy"] == policy
    counters = finished["state"]["counters"]
    assert counters["policy_decisions"] >= 3 and counters["slm_decisions"] == 0
    steps = [item["step"] for item in finished["state"]["experiments"]]
    assert len(steps) <= 7 and "prune_model" not in steps
    if policy == "fixed":
        assert steps[:3] == ["baseline_training", "run_nas", "measure_step"]
    if policy == "rules":
        assert len(steps) == 7 and steps[1] == "optimize_topology"


def test_goal_request_accepts_and_keeps_the_policy() -> None:
    from pydantic import ValidationError

    from app.routers.supervisor import GoalRequest

    assert GoalRequest(dataset="mnist").model_dump()["decision_policy"] == "slm"
    assert GoalRequest(dataset="mnist", decision_policy="rules").model_dump()["decision_policy"] == "rules"
    with pytest.raises(ValidationError):
        GoalRequest(dataset="mnist", decision_policy="oracle")


# ------------------------------------------------------------------ campaign scripts
SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def test_campaign_report_names_and_policy_flag(monkeypatch) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import slm_compare_campaign as campaign

    assert campaign.report_path("cifar10", "dirichlet_a05", "rules", 7).name == "slmcmp-cifar10-dirichlet_a05-rules-max7.md"
    drift = campaign.report_path("cifar10", "dirichlet_a05", "tuned", 7, "drift-2026-12-07")
    assert drift != campaign.report_path("cifar10", "dirichlet_a05", "tuned", 7)
    assert drift.name == "slmcmp-cifar10-dirichlet_a05-tuned-max7-drift-2026-12-07.md"
    seen: dict = {}
    monkeypatch.setattr(campaign, "switch_model", lambda model: seen.setdefault("switched", model))
    monkeypatch.setattr(campaign.paper_campaign, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    campaign.run_arm("mnist", "dirichlet_a05", 17, "random", 7)
    assert "switched" not in seen
    argv = seen["argv"]
    assert argv[argv.index("--decision-policy") + 1] == "random"
    assert argv[argv.index("--max-experiments") + 1] == "7"


def test_paper_campaign_refuses_an_old_backend(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    class OldApi:
        def __init__(self, *args) -> None:
            pass

        def call(self, method, path, body=None):
            if path == "/openapi.json":
                return {"components": {"schemas": {"GoalRequest": {"properties": {"dataset": {}}}}}}
            raise AssertionError("no run may be created on an old backend")

    monkeypatch.setattr(paper_campaign, "Api", OldApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    with pytest.raises(SystemExit, match="decision_policy"):
        paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--decision-policy", "rules",
                             "--out", str(tmp_path / "report.md")])


# ------------------------------------------------------------------ round-2 review items
def test_rules_ignore_a_step_whose_measurement_failed() -> None:
    goal = default_goal(**FAIR, decision_policy="rules")
    state = after_baseline(0.80)
    measured(state, "optimize_topology", 0.85)
    state["completed_steps"].append("optimize_aggregation")
    state["experiments"] += [{"step": "optimize_aggregation"}, {"step": "measure_step", "measures": "optimize_aggregation", "status": "failed"}]
    assert last_measured_gain(state) == (None, None)
    # falls back to rule 1 (non-IID: communication family), not to the topology gain
    assert policy_decision(goal, state).step == "optimize_sync"


def test_rules_switch_after_a_learned_topology_that_lost() -> None:
    goal = default_goal(**FAIR, decision_policy="rules")
    state = after_baseline(0.80)
    state["completed_steps"].append("learn_topology")
    state["experiments"].append({"step": "learn_topology", "validation_accuracy": 0.75})
    assert last_measured_gain(state)[0] == "learn_topology"
    assert policy_decision(goal, state).step == "run_nas"


def test_rules_move_on_when_a_family_is_exhausted() -> None:
    goal = default_goal(**{**FAIR, "max_experiments": 20}, decision_policy="rules")
    state = after_baseline(0.80)
    measured(state, "run_nas", 0.90)  # helped, but HPO needs a custom architecture
    assert policy_decision(goal, state).step == "optimize_topology"


def test_greedy_follows_the_fine_tuning_priors() -> None:
    priors = json.loads((Path(__file__).resolve().parents[3] / "finetune" / "slm-supervisor" / "priors.json").read_text())
    for split, table in GREEDY_PRIORS.items():
        assert table == pytest.approx({k: round(v, 3) for k, v in priors[split].items()}, abs=1e-3)
    goal = default_goal(**FAIR, decision_policy="greedy")
    state = after_baseline()
    order = []
    for _ in range(3):
        step = policy_decision(goal, state).step
        order.append(step)
        measured(state, step, 0.8)
    assert order == ["optimize_topology", "run_nas", "optimize_aggregation"]


def test_policy_arms_do_not_prune_when_the_target_is_met() -> None:
    state = after_baseline(0.999)
    state["experiments"][0]["status"] = "completed"
    for policy in ("fixed", "random", "rules", "greedy"):
        decision = rule_decision(default_goal(**FAIR, decision_policy=policy), state, 600)
        assert decision is not None and decision.step == "finish_workflow"


# ------------------------------------------------------------------ round-3 review items
def test_each_run_records_the_backend_code_version(sessions) -> None:  # noqa: F811
    supervisor = make_supervisor(sessions, FakeCluster(), FakeSLM([]))
    run = supervisor.create_run(default_goal(**FAIR, decision_policy="fixed"))
    version = supervisor.get_run(run["id"])["state"]["code_version"]
    assert set(version) == {"commit", "dirty"}


class NewApi:
    def __init__(self, *args) -> None:
        self.created = 0

    def call(self, method, path, body=None):
        if path == "/openapi.json":
            return {"components": {"schemas": {"GoalRequest": {"properties": {"decision_policy": {}}}}}}
        if path == "/api/supervisor/version":
            return {"commit": "abc", "dirty": False}
        if method == "GET" and path.startswith("/api/supervisor/runs/"):
            return {"goal": {"decision_policy": "slm"}}
        self.created += 1
        raise AssertionError("no run may be created here")


def test_paper_campaign_refuses_a_dirty_tree(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    monkeypatch.setattr(paper_campaign, "Api", NewApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    monkeypatch.setattr(paper_campaign, "code_version", lambda: {"commit": "abc", "dirty": True})
    with pytest.raises(SystemExit, match="uncommitted"):
        paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--out", str(tmp_path / "r.md")])


def test_paper_campaign_checks_the_policy_of_a_resumed_run(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    report = tmp_path / "r.md"
    report.with_suffix(".json").write_text(json.dumps({"runs": [], "active": {"seed": 17, "run_id": "old"}}))
    monkeypatch.setattr(paper_campaign, "Api", NewApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    monkeypatch.setattr(paper_campaign, "code_version", lambda: {"commit": "abc", "dirty": False})
    with pytest.raises(SystemExit, match="another decision_policy"):
        paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--seeds", "17",
                             "--decision-policy", "rules", "--out", str(report)])


# ------------------------------------------------------------------ round-4 review items
EVIDENCE = Path(__file__).resolve().parents[3] / "docs" / "evidence"


def test_the_budget_guard_never_applied_to_the_collected_slm_runs() -> None:
    """Replay the 24 SLM max7 runs: every search step started with 1, 3 or 5 of 7 experiments used,
    so no SLM decision was made at 6 of 7, the only point where the new guard removes steps."""
    files = [EVIDENCE / f"slmcmp-{ds}-dirichlet_a05-{arm}-max7.json"
             for ds in ("mnist", "fashion_mnist", "femnist", "cifar10") for arm in ("base", "tuned")]
    runs = [run for f in files for run in json.loads(f.read_text(encoding="utf-8"))["runs"]]
    assert len(runs) == 24
    for run in runs:
        steps = [item["step"] for item in run["steps"]]
        assert len(steps) == 7
        starts = [index for index, step in enumerate(steps) if step in SEARCH_STEPS]
        assert starts == [1, 3, 5], (run["run_id"], steps)


def test_paper_campaign_refuses_a_backend_on_other_code(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    class StaleApi(NewApi):
        def call(self, method, path, body=None):
            if path == "/api/supervisor/version":
                return {"commit": "old", "dirty": True}
            return super().call(method, path, body)

    monkeypatch.setattr(paper_campaign, "Api", StaleApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    monkeypatch.setattr(paper_campaign, "code_version", lambda: {"commit": "abc", "dirty": False})
    with pytest.raises(SystemExit, match="restart the backend"):
        paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--out", str(tmp_path / "r.md")])


def test_paper_campaign_refuses_to_mix_policies_in_one_report(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    report = tmp_path / "r.md"
    report.with_suffix(".json").write_text(json.dumps({"runs": [{"seed": 17, "status": "completed", "run_id": "a"}], "goal": {}}))
    monkeypatch.setattr(paper_campaign, "Api", NewApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    monkeypatch.setattr(paper_campaign, "code_version", lambda: {"commit": "abc", "dirty": False})
    with pytest.raises(SystemExit, match="another --out"):
        paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--decision-policy", "fixed", "--out", str(report)])


def test_code_version_ignores_evidence_but_not_untracked_code(tmp_path) -> None:
    import subprocess

    from app.core.version import read_code_version

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
    (tmp_path / "scripts").mkdir(); (tmp_path / "docs" / "evidence").mkdir(parents=True)
    (tmp_path / "scripts" / "a.py").write_text("x = 1"); (tmp_path / "docs" / "evidence" / "e.json").write_text("{}")
    git("add", "."); git("commit", "-qm", "init")
    assert read_code_version(tmp_path)["dirty"] is False
    (tmp_path / "docs" / "evidence" / "e.json").write_text('{"x": 1}')
    assert read_code_version(tmp_path)["dirty"] is False
    (tmp_path / "scripts" / "new.py").write_text("y = 2")
    assert read_code_version(tmp_path)["dirty"] is True


# ------------------------------------------------------------------ round-5 review item 6
def test_paper_campaign_records_code_versions_in_the_progress_file(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(SCRIPTS))
    import paper_campaign

    version = {"commit": "abc", "dirty": False}

    class RunApi(NewApi):
        def call(self, method, path, body=None):
            if method == "POST" and path == "/api/supervisor/runs":
                return {"id": "run-1", "goal": {**body}}
            return super().call(method, path, body)

    finished = {
        "id": "run-1", "status": "completed", "goal": {"decision_policy": "fixed"},
        "state": {"code_version": version, "experiments": [], "best": {}}, "events": [],
    }
    monkeypatch.setattr(paper_campaign, "Api", RunApi)
    monkeypatch.setattr(paper_campaign, "api_token", lambda: "x")
    monkeypatch.setattr(paper_campaign, "code_version", lambda: dict(version))
    monkeypatch.setattr(paper_campaign, "wait_for_run", lambda api, run_id: finished)
    report = tmp_path / "r.md"
    assert paper_campaign.main(["--dataset", "mnist", "--target", "0.99", "--seeds", "17",
                                "--decision-policy", "fixed", "--out", str(report)]) == 0
    progress = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert progress["code_versions"] == [version]
    assert progress["runs"][0]["code_version"] == version
    assert progress["runs"][0]["decision_policy"] == "fixed"
