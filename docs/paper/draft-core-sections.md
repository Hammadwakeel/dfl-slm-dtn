# Paper draft: core sections (gap, contributions, formulation, DTN role)

Status: working draft, revision 2 (2026-12-06), after the first reviewer round. Numbers marked
**[pending]** come from the policy-arm campaign (`docs/baselines-plan.md`) that is running now.
Items marked **[after campaign]** need a code change or a short offline test that cannot run
while the campaign is on the cluster (Section 7).

Working title: *A Small Language Model as the Decision Layer of Decentralized Federated Learning
on Eight Jetsons: Equal-Budget Measured Decisions against Non-Language Policies*

---

## 1. Research gap

Decentralized federated learning (DFL) removes the aggregation server, but a deployment still
has coupled design choices:
- the model architecture and its training hyperparameters;
- the communication topology;
- the aggregation rule;
- the synchronization mode.

Their value depends on the label skew of the data and on the hardware and network. Under non-IID
data the consensus distance between peers, which the topology controls, slows decentralized SGD
(Koloskova et al., ICML 2020; Kong et al., ICML 2021). Classic tools choose such settings by
budgeted search (Bayesian optimization, successive halving and Hyperband, bandits). Learned DFL
topologies optimize the communication graph directly.

Language-model agents are now proposed as FL controllers:
- **FL-MAESTRO** (Wu et al., IEEE GLOBECOM 2026, arXiv 2608.20518): three specialist LLM agents
  (topology, resource allocation, aggregation) and a coordinator decide each round on the server.
  A non-LLM feasibility check validates each decision before the round runs, much like our action
  masking and schema validation; that layer is therefore not claimed as novel. The differences are
  a 4B model on an edge device of the cluster, equal-budget measurement of every step with keep or
  revert, and a real 8-device cluster.
- **Agentic Federated Learning** (Jarczewski et al., arXiv 2604.04895): a position paper with
  server-side and client-side LLM agents. It reports no experiments.
- **KNEXA-FL** (Singh et al., AAAI 2026, arXiv 2601.17133): peer-to-peer LLM federation paired by a
  central LinUCB bandit matchmaker. The controller is a bandit, not a language model.
- LLM agents for AutoML and HPO propose training configurations from a prompt. They are evaluated
  on servers, not on federated edge clusters. **[bib entries to add]**

**Gap.** We found no work that:
1. uses a *small* (4B) language model, running on an edge device of the cluster, to choose the
   optimization steps of a *real* DFL deployment;
2. measures every chosen step with an equal-length training run;
3. compares the model's choices with non-language policies at the same experiment count.

Search protocol: arXiv, OpenAlex and web search on 2026-12-03 for combinations of "federated",
"decentralized", "LLM"/"language model", "agent", "orchestration", "topology", "Jetson".
**[to be repeated and logged before submission]**

**What is not claimed.**
- Orchestration in this system is centralized: a supervisor on a host PC runs the workflow, and
  only the language-model inference runs on the master Jetson.
- Only the training and aggregation are decentralized, peer to peer.
- The novelty is the small on-device model, the real hardware and the measured, equal-budget
  decisions. It is not decentralized control.

## 2. Contributions

1. **System.** A supervisor in which Qwen3.5 4B (Q4_K_M, served by Ollama on the master Jetson Orin
   Nano) chooses each optimization step for an 8-Jetson DFL cluster.
   - It chooses from a compact, state-filtered tool set: NAS, HPO, topology sweep, learned topology
     (APG), aggregation sweep, synchronization sweep, finish.
   - The supervisor runs on a host PC together with a digital-twin-based control and evidence layer
     (Section 4).
2. **Experiment-count parity protocol.**
   - Every training run uses the same rounds × local epochs.
   - Baseline-architecture runs start from the same installed initial weights. A new architecture
     from NAS or HPO starts from a seed-derived initialization.
   - Each search step is followed by a measurement of the same length. The change is kept if the
     measurement is within τ = 0.5 points of the best so far.
   - The agent's run becomes an order-dependent ablation, and all arms are compared at the same
     *number of experiments*.
   - An experiment does not cost the same compute for every step type: a topology sweep trains
     5 candidates × 4 rounds, and NAS searches for up to 600 s and then runs a 5 × 2 federated
     check. Wall-clock and device-hours per arm will therefore be reported next to every gain
     **[pending]**.
3. **Distillation of measured priors into the SLM.**
   - A teacher ranks steps by their mean measured validation gain per Dirichlet split, computed
     from 38 fair runs (`finetune/slm-supervisor/priors.json`). A LoRA adapter is trained on its
     decisions. This is supervised distillation from a heuristic teacher.
   - The teacher depends only on the split, so the tuned SLM is expected to reproduce one ranking
     per split. It did: on the cluster it chose the greedy order (topology, NAS, aggregation) in
     12 of 12 α = 0.5 runs.
   - On 149 held-out CIFAR-10 decisions, agreement with the teacher rose from 42.3% (base) to 100%.
     Both models gave 100% valid tool calls.
   - This was scored on the merged Hugging Face model with greedy decoding. The deployed model (the
     unfused Q4_K_M GGUF, temperature 0.1) is to be scored on the same 149 decisions
     **[after campaign]**. How the 149 were sampled from the 3,698 test decisions is to be stated
     **[to document]**.
4. **Comparison with non-language policies** (fixed order, seeded random, expert rules, greedy order
   from the same priors) on 4 datasets × 3 seeds.
   - Drift control, Holm correction, an equivalence test for tuned vs. greedy.
   - The analysis plan was fixed and committed (9deb333, 2026-12-05) before the policy arms ran.
     The SLM arms had already been collected and inspected, so the plan is not a pre-registration.
   - Results: **[pending]**.
5. **Null results, reported as findings.** The primary metric is the gain of the validation-selected
   model over the run's own baseline (plan, Section "Analysis"). Prune results are excluded from
   the selection (see item 1 of Section 7).

| Split, budget | Tuned − base gain (points) | SD | 95% CI | Paired t p | Wilcoxon p | n |
|---|---|---|---|---|---|---|
| α = 0.5, 7 experiments | +0.37 | 1.46 | [−0.56, +1.30] | 0.40 | 0.91 | 12 |
| α = 0.1, 16 experiments | −2.82 | 7.55 | [−7.62, +1.98] | 0.22 | 0.38 | 12 |

   - On absolute best test accuracy (the metric of `slmcmp-max7-summary-2026-12-03.md`), the
     α = 0.5 difference is +0.66 (SD 1.70, p = 0.20).
   - The two metrics differ because paired runs re-train the identical baseline, and that baseline
     itself varies between runs (α = 0.5: mean +0.29, SD 0.49; α = 0.1: SD 1.94, up to 5.6 points).
   - With all models selectable (prune included), α = 0.1 is −2.07 (SD 5.80, p = 0.24). In 2 tuned
     runs (MNIST seed 17, FEMNIST seed 2026) the selected model was the pruned one, which had
     received an extra fine-tune.
   - Neither difference is significant. The minimum detectable effect (80% power, n = 12,
     about 0.89 × SD of the paired gain difference) is about 1.3 points at α = 0.5 (SD 1.46) and
     about 6.7 points at α = 0.1 (SD 7.55), so the α = 0.1 data cannot rule out a loss of that size.
   - The base SLM chose `run_nas`, the first tool in the list, as its first step in 12 of 12 runs
     at both splits. Whether this is tool-order position bias is tested by permuting the tool
     order **[after campaign]**.

## 3. Problem formulation

**Cluster.**
- n = 8 workers V = {1..n} on a shared Wi-Fi network.
- Each worker's local data D_i comes from a Dirichlet(α) label split.
- A master Jetson dispatches training and serves the SLM. A host PC runs the supervisor and the
  DTN.

**Configuration.** A DFL configuration is c = (a, h, G, φ, s):
- a: model architecture (the installed baseline CNN or a NAS result);
- h: learning rate and batch size (Adam throughout; HPO searches these two);
- G: directed communication graph (directed ring, bidirectional ring, mesh, chain, star, or a graph
  learned by APG);
- φ: aggregation rule (FedAvg, uniform, Metropolis, trimmed mean);
- s: synchronization mode (sync, semi-sync, async).

Training c for R rounds of E local epochs gives a validation accuracy v(c) and a test accuracy
u(c). Each is the mean over the 8 workers' models, scored by the DTN on the global split. Runs with
the baseline architecture start from the installed initial weights θ₀; a new architecture starts
from a seed-derived initialization.

**Steps.** A step k ∈ K = {NAS, HPO, topology sweep, APG, aggregation sweep, sync sweep} proposes a
change to one component of c.
- In fair mode a measurement m_k = v(c ⊕ change_k) follows each search, with the same (R, E).
- Except for APG, the change is kept if m_k ≥ v* − τ (τ = 0.005, where v* is the best validation
  accuracy so far), and reverted otherwise.
- APG trains as part of its own step and is kept only if its accuracy is at least v* (τ = 0).
- HPO is offered when the architecture to tune is custom. That is the NAS result if NAS kept one,
  else the installed baseline if it is custom **[per-dataset table to add]**.

**Budget.** B counts experiments: the baseline costs 1, a search 1, a measurement 1, and APG
1 (search and training together).
- At α = 0.5 (B = 7) the baseline and 3 measured steps fit, so a policy chooses and orders 3 of
  the 6 steps.
- At α = 0.1 (B = 16) the budget was not binding (runs used 12 experiments, 13 with prune), so
  all steps ran and only the order differed.

**Decision problem.** At each decision point t, a policy π maps the state x_t to a step,
k_t = π(x_t) ∈ A_π(x_t). The state x_t is the JSON built by `prompt_state`:
- the goal and the remaining experiments;
- the completed steps;
- the best result and the last 3 experiments;
- the selected components;
- the cluster summary {workers_ready, min_free_mb}.

**Action sets.** A(x_t) removes completed steps, steps that failed twice, and measured steps that
would overrun B. On top of that:
- **SLM arms:** in fair mode `finish_workflow` is withheld while a search step fits and the target
  is unmet. Every SLM run ended by a rule finish. `prune_model` is offered once no search step
  remains. It never fit at B = 7, but ran at B = 16. Fair mode will forbid it **[after campaign]**.
- **Policy arms:** choose only among search steps, never prune, and finish when no search step fits.

**Objective.** Maximize J(π) = u(c*) − u(c₀), with c* = argmax over measured, non-pruned c of v(c),
where c₀ is the run's own baseline.
- c* is the maximum over at most 4 noisy measurements, including the baseline. This floors the
  gain near 0 and biases it upward (winner's curse). The bias grows with the number of measured
  candidates, and the arms measure the same number at B = 7.
- Measured gains are not additive: each depends on the steps before it.

**Policies compared.**

| Arm | Policy |
|---|---|
| π_base | Qwen3.5 4B, prompt only |
| π_tuned | LoRA distilled from the prior-ranking teacher |
| π_greedy | steps sorted by the same priors |
| π_rules | expert rules from the literature |
| π_fixed | the system's default order: NAS, HPO, APG when HPO is offered (it then never reaches topology, the step with the largest prior); NAS, APG, topology sweep when it is not. How often topology was reached is reported. It is a weak reference, not a tuned baseline |
| π_random | seeded uniform choice |

No model-free budgeted search baseline (bandit or Bayesian-optimization step selector) is included.
This is a limitation (Section 6).

## 4. Role of the digital twin network

The DTN is framed as a **digital-twin-based control and evidence layer**. It keeps a live mirror of
the cluster and decides whether, and which, actions may run. It does not predict training
outcomes. Its functions:

1. **Mirror.**
   - A poller keeps per-device readiness and free memory.
   - The supervisor polls the master's experiment status.
   - The SLM sees only a two-number summary {workers_ready, min_free_mb}. It was constant in these
     campaigns (8 ready), so no recorded decision depended on twin state.
2. **Admission.**
   - A step starts only when every registered worker is online and training-ready, with at least
     1,200 MB free (a worker whose free memory is unknown passes).
   - Otherwise the DTN cleans worker memory once and waits, and ends the run as blocked after
     10 minutes.
   - Before every run it restarts bloated worker services.
3. **Action masking and validation.**
   - It computes A(x_t) and validates every SLM reply against the tool's JSON schema, with one
     repair prompt and a recorded fallback.
   - The SLM never sees the 14 raw coordinator tools. In one benchmark state with 5 repeats per
     setting, the SLM picked the read-only `get_results` with the full tool set (5 of 5, at each of
     two context sizes) and a useful step with 5 compact steps (5 of 5 per setting).
4. **Execution and audit.**
   - Steps run through an audited controller that honours a global STOP.
   - Every action, decision source and result is stored.
   - A backend restart resumes the run from its saved stage.
5. **Independent evaluation.**
   - Global validation and test accuracy are computed on the global splits, not reported by the
     workers.
   - If global evaluation fails, the worker-local accuracy currently stays in the experiment and
     could become the best. No included run is affected. The code will make unevaluated
     experiments ineligible **[after campaign]**.
6. **Reproducibility (policy arms only).**
   - Since 9deb333 each run records the backend commit and a dirty flag, and the campaign refuses
     uncommitted code or a backend on other code. The policy arms run on a54f8af.
   - The SLM arms ran before this check existed (Section 6).

**What the DTN would need to become a twin in the full sense:** predict a step's effect or cost
from its mirror (for example from the priors or a surrogate), and use the prediction to rank or
mask steps. This is future work and is not claimed.

## 5. Answers to the reviewer's questions (to be expanded in the paper)

- **(a) Why a language model if the tuned SLM equals a 6-entry lookup?**
  - On the evaluated splits it adds nothing over the lookup (12 of 12 agreement). That is a result.
  - What an SLM could add (unseen splits, free-text operator goals, explaining decisions, the
    read-only Q&A mode) is not tested here and is not claimed.
- **(b) Position bias of the base SLM:** permutation test **[after campaign]**.
- **(c) Decision latency and energy vs. training time:** the master returns `latency_ms`, but the
  backend did not store it, so for the existing runs latency can only be estimated from event
  timestamps. Energy is not measured **[limitation]**.
- **(d) Does any decision depend on twin state?** No: the cluster summary was constant (Section 4,
  item 1). In the included runs there were 0 fallbacks, and the offline evaluation
  gave 100% valid tool calls, so the effect of removing the DTN is not measured here. Its
  admission, cleanup and repair functions are design motivation from earlier failures (browser-
  driven loop, worker memory growth, `docs/agentic-slm-architecture.md`). The count of remediation,
  repair and admission-wait events per run will be reported **[pending]**.
- **(e) The weak directed-ring baseline:** at α = 0.1 the topology step dominates the gain
  (leave-one-out: +21.6 points on Fashion-MNIST, +29.5 on FEMNIST, `fair-ablation-2026-11-21.md`).
  Gains are reported per step, not only in total.
- **(f) Robustness to τ, budget and α ∈ {0.3, 0.9}:** not run for the policy arms
  **[limitation]**.
- **(g) Pinning of Jetson code and model digests:** see Section 6.

## 6. Threats to validity

- **Sample size.** n = 12 cells per arm (4 datasets × 3 seeds), one Dirichlet α per campaign.
- **In-sample cells.** The tuned SLM and the greedy arm use priors from runs on the same seeds and
  partitions for MNIST, Fashion-MNIST and FEMNIST. Only CIFAR-10 is out of sample.
- **Separate budgets.** The α = 0.1 comparison used B = 16 and the α = 0.5 comparison B = 7. They
  are reported separately.
- **Noise.** One shared Wi-Fi network. The same seed and configuration can differ by up to
  14.3 points at α = 0.1 (Fashion-MNIST seed 2026 baseline: 38.58 vs. 52.88,
  `fair-ablation-2026-11-21.md`).
- **Timing.**
  - The policy arms run about one week after the SLM arms; the drift control decides whether they
    can be compared.
  - At α = 0.1, the MNIST base arm ran on 2026-11-30 and the tuned arm on 2026-12-03/04, not
    interleaved.
  - MNIST α = 0.1 tuned seed 42 was re-run on 2026-12-04 after a failed global evaluation
    (`slmcmp-mnist-dirichlet_a01-tuned-seed42-evalfailed.json`).
- **SLM-arm provenance.**
  - The SLM evidence records the decisions and their rationales, but not the allowed lists, the
    prompt state, the decision source per step, or the Ollama model digest.
  - Decoding used temperature 0.1 with no fixed seed.
  - The base and tuned models were switched through the master's environment.
  - Supervisor code changed during or after the SLM window only in 0c2779a and 9deb333. 0c2779a
    added a read-only endpoint listing a run's commands and did not change decisions.
  - The budget guard that removes measured steps which would overrun B was added in 9deb333,
    after the SLM arms ran. It changed nothing they saw: the third measured step always started
    with 5 of 7 experiments used.
  - Jetson-side code (`master/`, `worker/`) is not version-checked automatically. `git log` shows
    no change since 2026-11-28.
- **Missing baseline.** No model-free budgeted search baseline (bandit or Bayesian optimization)
  is included.
- **Energy.** Not measured.

## 7. Follow-up work (ordered; [after campaign] = needs the cluster free or a code change)

1. Fair mode: forbid `prune_model` when `measure_each_step` is on. Exclude prune results from
   selection in every analysis (done in the numbers above).
2. Make experiments without a global evaluation ineligible for best.
3. Record per decision: the allowed list, `prompt_state`, the decision source, the model digest
   and `latency_ms`.
4. Score the deployed GGUF on the 149 held-out decisions. Document how the 149 were sampled.
5. Tool-order permutation test for the base SLM: replay the recorded decision states with seeded
   permutations of the tool list on the master Jetson. This is offline, with no training.
6. Report device-hours per arm.
7. Add bib entries. Repeat and log the literature search.
