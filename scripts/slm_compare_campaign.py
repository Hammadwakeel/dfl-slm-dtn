"""Base vs fine-tuned supervisor SLM on the real cluster, one training budget per dataset.

Every supervisor run is a fair run (``--measure-each-step``): the baseline and every
model the run compares with it are trained with the dataset's rounds x local epochs,
from the same initial weights. Harder datasets get a larger budget so the models
converge; the budget never changes inside a dataset.

With ``--max-experiments 16`` a run has room for the full pipeline (NAS, topology,
aggregation, sync, HPO, learned topology and pruning), so the SLM's order and choice of
steps, not a tight cap, decide the final accuracy. ``--max-experiments 7`` leaves room for
only three measured steps, so there the SLM's choice of step matters most; those runs write
``slmcmp-*-<arm>-max7.*``. (An earlier base-only pass at 7 is kept as
``slmcmp-*-base-max7-2026-11-28.*``.)
That choice is the only difference between the two arms: both arms see the same
datasets, splits, seeds, budgets and supervisor code. The model on the master is
switched before each run, and the arm that runs first alternates by seed.

    python scripts/slm_compare_campaign.py --splits dirichlet_a05
    python scripts/slm_compare_campaign.py --splits dirichlet_a05 dirichlet_a01 --datasets cifar10
    python scripts/slm_compare_campaign.py --splits dirichlet_a05 --max-experiments 7
    python scripts/slm_compare_campaign.py --arms fixed random rules --max-experiments 7
    python scripts/slm_compare_campaign.py --arms maestro_rules bo_tpe config_random --max-experiments 7         --datasets mnist fashion_mnist femnist --link-bandwidth-mbps <measured>

Progress lives in each arm's ``docs/evidence/slmcmp-*.json``; re-running resumes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import paper_campaign  # noqa: E402

MASTER = "hammad@192.168.11.15"
ENV_FILE = "/etc/dfl-slm-master.env"
SERVICE = "dfl-slm-master"
MODELS = {"base": "qwen3.5:4b", "tuned": "qwen3.5-dfl:4b"}
# Second SLM (plan part L): the SLM Agent unchanged, with Phi-4-mini 3.8B as its model.
PHI_MODEL = "phi4-mini"
# The Ollama options the master sends (num_ctx), so a warm-up loads the model exactly as the agent's calls will.
MASTER_NUM_CTX = 4096
# Cost-aware SLM agent (docs/cost-aware-plan.md): the base model with the cost-aware goal.
COST_AWARE = {"costaware": "base"}
# Non-language baseline arms: the supervisor picks steps with a fixed sequence, a seeded
# random choice or hand-written rules, under the same budget and accept rule.
POLICIES = ("fixed", "random", "rules", "greedy")
# Literature baselines that train whole configurations (docs/baselines-plan.md):
# FL-MAESTRO's RuleBasedJoint (ported), TPE and random configuration search.
LITERATURE = ("maestro_rules", "bo_tpe", "config_random", "topo_ring", "topo_complete", "hyperband", "maestro_llm", "fedprox")
# SLM Agent choosing whole configurations itself, no sweeps (docs/slm-direct-plan.md).
DIRECT = ("slm_direct",)
# Plan parts L and M: the SLM Agent with a second model, and without the digital twin's feedback.
DIRECT_VARIANTS = {"slm_direct_phi": ("slm_direct", PHI_MODEL), "slm_direct_notwin": ("slm_direct_notwin", MODELS["base"])}
# Decision-maker ablation of the SLM Agent: its configuration space without the SLM (no language model).
DIRECT_CONTROLS = ("direct_random", "direct_fixed", "direct_tpe")
POLICIES = (*POLICIES, *LITERATURE, *DIRECT, *DIRECT_CONTROLS)
ARM_POLICY = {arm: policy for arm, (policy, _model) in DIRECT_VARIANTS.items()}
ARMS = (*MODELS, *COST_AWARE, *POLICIES, *DIRECT_VARIANTS)
# rounds x local epochs per dataset (the same for the baseline and every compared model)
BUDGETS = {
    "mnist": {"rounds": 5, "local_epochs": 3, "time_budget": 360},
    "fashion_mnist": {"rounds": 10, "local_epochs": 5, "time_budget": 480},
    "femnist": {"rounds": 15, "local_epochs": 5, "time_budget": 720},
    "cifar10": {"rounds": 20, "local_epochs": 5, "time_budget": 1080},
    "cifar100": {"rounds": 20, "local_epochs": 5, "time_budget": 1080},
    "uci_har": {"rounds": 10, "local_epochs": 5, "time_budget": 480},
    "gtsrb": {"rounds": 15, "local_epochs": 5, "time_budget": 720},
}
SEEDS = (17, 42, 2026)
MAX_EXPERIMENTS = 16
TARGET = 0.995  # out of reach, so no run stops early on the target


def log(message: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def ssh(command: str, timeout: int = 120, attempts: int = 4) -> str:
    """Run ``command`` on the master. Every command here is idempotent, so a Wi-Fi stall
    (timeout or ssh's own connection error, exit 255) is retried instead of ending the campaign."""
    for attempt in range(1, attempts + 1):
        try:
            result = subprocess.run(
                # -n and DEVNULL: ssh.exe launched from a detached console can otherwise wait on
                # the inherited stdin after the remote command has finished
                ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                 "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", MASTER, command],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                # Give ssh.exe its own hidden console: once the console that started a long campaign is
                # gone, ssh.exe cannot attach to it and exits with 0xC0000142 (3221225794).
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            error = f"ssh timed out after {timeout} s"
        else:
            if result.returncode == 0:
                return result.stdout
            error = f"ssh failed ({result.returncode}): {result.stderr.strip()[-400:]}"
            if result.returncode != 255:
                raise RuntimeError(error)
        if attempt < attempts:
            log(f"{error}; retrying in 30 s ({attempt}/{attempts - 1})")
            time.sleep(30)
    raise RuntimeError(error)


def current_model() -> str:
    line = ssh(f"sudo -n grep -E '^SLM_MODEL_NAME=' {ENV_FILE}").strip()
    return line.split("=", 1)[1] if "=" in line else ""


def switch_model(model: str) -> None:
    """Point the master's SLM service at ``model`` and wait until it serves it."""
    if model not in ssh("ollama list"):
        raise RuntimeError(f"{model} is not installed in Ollama on the master")
    if current_model() == model:
        warm_model(model)
        return
    log(f"switching the master SLM to {model}")
    ssh(f"sudo -n sed -i 's|^SLM_MODEL_NAME=.*|SLM_MODEL_NAME={model}|' {ENV_FILE} && sudo -n systemctl restart {SERVICE}")
    # waitress imports master.wsgi, so app.main() and its startup log line never run: check
    # the model in the running service's environment and that the API answers again
    probe = (
        f"pid=$(systemctl show -p MainPID --value {SERVICE}); "
        r"sudo -n cat /proc/$pid/environ | tr '\000' '\012' | grep '^SLM_MODEL_NAME='; "
        "curl -s -o /dev/null -w 'http=%{http_code}' -m 5 localhost:5003/status"
    )
    for _ in range(30):
        time.sleep(5)
        state = ssh(probe + "; true")
        if f"SLM_MODEL_NAME={model}\n" in state and "http=000" not in state:
            # unload every other model so only one ~4B model holds Jetson memory
            ssh(f"for m in $(ollama ps | awk 'NR>1 {{print $1}}'); do [ \"$m\" = \"{model}\" ] || ollama stop \"$m\"; done; true")
            warm_model(model)
            return
    raise RuntimeError(f"the master did not restart with {model}")


def warm_model(model: str) -> None:
    """Load ``model`` before the run, with the master's own options and keep-alive, and check that it answers.

    The master's calls time out after 120 s and a cold load on the Jetson takes about as long (plan part J,
    2026-12-15), so a model switch must never leave the first decision of a run to load the model.
    """
    body = ('{"model": "%s", "messages": [{"role": "user", "content": "OK"}], "stream": false, "think": false, '
            '"keep_alive": "24h", "options": {"num_ctx": %d, "num_predict": 1}}' % (model, MASTER_NUM_CTX))
    out = ssh(f"curl -s -m 600 localhost:11434/api/chat -d '{body}'; true")
    if '"done":true' not in out.replace(" ", ""):
        raise RuntimeError(f"warm-up of {model} failed: {out[:200]}")
    loaded = ssh("ollama ps")
    if model not in loaded:
        raise RuntimeError(f"{model} is not loaded after the warm-up")


def report_path(dataset: str, split: str, arm: str, max_experiments: int = MAX_EXPERIMENTS, tag: str = "") -> Path:
    suffix = "" if max_experiments == MAX_EXPERIMENTS else f"-max{max_experiments}"
    if tag:
        # A tagged repeat (e.g. a drift check) never resumes into, or overwrites, the original.
        suffix += f"-{tag}"
    return REPO_ROOT / "docs" / "evidence" / f"slmcmp-{dataset}-{split}-{arm}{suffix}.md"


def run_arm(dataset: str, split: str, seed: int, arm: str, max_experiments: int = MAX_EXPERIMENTS, tag: str = "",
            link_bandwidth_mbps: float | None = None, compression: str = "none") -> int:
    budget = BUDGETS[dataset]
    if arm in MODELS:
        switch_model(MODELS[arm])
        who = f"{arm} SLM ({MODELS[arm]})"
    elif arm in COST_AWARE:
        switch_model(MODELS[COST_AWARE[arm]])
        who = f"cost-aware SLM agent ({MODELS[COST_AWARE[arm]]})"
    elif arm in DIRECT:
        switch_model(MODELS["base"])
        who = f"SLM Agent, direct configuration ({MODELS['base']})"
    elif arm in DIRECT_VARIANTS:
        policy, model = DIRECT_VARIANTS[arm]
        switch_model(model)
        who = f"SLM Agent variant {arm} (policy {policy}, {model})"
    elif arm == "maestro_llm":
        # FL-MAESTRO's agents run on the same on-device base model as the base SLM arm.
        switch_model(MODELS["base"])
        who = f"FL-MAESTRO agents ({MODELS['base']})"
    else:
        who = f"{arm} policy (no SLM)"
    log(f"{dataset} {split} seed {seed}: {who}, {budget['rounds']} rounds x {budget['local_epochs']} epochs, max {max_experiments} experiments")
    return paper_campaign.main([
        "--decision-policy", ARM_POLICY.get(arm, arm if arm in POLICIES else "slm"),
        "--dataset", dataset, "--split", split, "--measure-each-step",
        "--rounds", str(budget["rounds"]), "--local-epochs", str(budget["local_epochs"]),
        "--target", str(TARGET), "--seeds", str(seed),
        "--max-experiments", str(max_experiments), "--time-budget", str(budget["time_budget"]),
        "--out", str(report_path(dataset, split, arm, max_experiments, tag)),
        *(["--link-bandwidth-mbps", str(link_bandwidth_mbps)] if arm == "maestro_rules" else []),
        *(["--cost-aware"] if arm in COST_AWARE else []),
        *(["--compression", compression] if compression != "none" else []),
    ])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", nargs="+", default=["dirichlet_a05"])
    parser.add_argument("--datasets", nargs="+", default=list(BUDGETS), choices=list(BUDGETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", default=list(MODELS), choices=list(ARMS))
    parser.add_argument("--max-experiments", type=int, default=MAX_EXPERIMENTS,
                        help=f"experiment cap per run (default {MAX_EXPERIMENTS}; any other value adds -max<N> to the report names)")
    parser.add_argument("--link-bandwidth-mbps", type=float, default=None,
                        help="measured mean link bandwidth between the Jetsons (required by maestro_rules)")
    parser.add_argument("--compression", default="none", choices=("none", "int8"),
                        help="int8 peer exchange for a control run (use with its own --tag)")
    parser.add_argument("--tag", default="", help="suffix for a repeat (e.g. drift-2026-12-07), so it never reuses the original report")
    args = parser.parse_args(argv)
    if "maestro_rules" in args.arms and args.link_bandwidth_mbps is None:
        parser.error("maestro_rules needs --link-bandwidth-mbps")
    for split in args.splits:
        for dataset in args.datasets:
            for index, seed in enumerate(args.seeds):
                arms = list(args.arms) if index % 2 == 0 else list(reversed(args.arms))
                for arm in arms:
                    if run_arm(dataset, split, seed, arm, args.max_experiments, args.tag, args.link_bandwidth_mbps,
                               args.compression) != 0:
                        log(f"{dataset} {split} seed {seed} {arm} failed; stopping so it can be fixed")
                        return 1
    if any(arm in MODELS or arm in COST_AWARE or arm in DIRECT or arm == "maestro_llm" for arm in args.arms):
        switch_model(MODELS["base"])
    log("campaign complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
