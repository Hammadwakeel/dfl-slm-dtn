# Baselines: SLM vs. non-language decision policies (pre-registered plan)

Written 2026-12-05, before any baseline run, so the design and the analysis are fixed in advance.

## Question

Does the supervisor SLM (base `qwen3.5:4b`, fine-tuned `qwen3.5-dfl:4b`) choose optimization steps better
than orchestration without a language model? And does it add anything over a hard-coded order learned from
the same data?

## Arms

All arms get the same setup:
- the same datasets and seeds (17, 42, 2026);
- the same Dirichlet α = 0.5 split over 8 Jetson workers;
- the same rounds × local epochs per dataset and installed initial weights;
- the same accept rule: keep a step if its equal-budget measurement is within 0.5 points of the best;
- the same cap of **7 experiments** (the baseline plus 3 measured steps).

| Arm | Who picks the next step | Information it has |
|---|---|---|
| base | Qwen3.5 4B: `slmcmp-<ds>-dirichlet_a05-base-max7.json` (4 files) | prompt only |
| tuned | LoRA fine-tuned Qwen3.5 4B: `slmcmp-<ds>-dirichlet_a05-tuned-max7.json` (4 files) | trained on teacher decisions built from measured per-step gains |
| greedy | steps in decreasing mean measured gain, from the same priors the fine-tuning teacher used (`finetune/slm-supervisor/priors.json`; a test checks the copy). For α = 0.5 that is topology, NAS, aggregation, sync, HPO, APG. | the same data as the tuned SLM, no language model |
| rules | expert rules (below) | literature only |
| fixed | the supervisor's built-in default order. Under the cap it runs **NAS, HPO, APG** and ends with 6 experiments. HPO is skipped if NAS kept no custom architecture, and the next default step runs instead. | none |
| random | uniform over the allowed search steps (the same set the SLM is offered), seeded by sha256(dataset, split, seed, step index) | none |

Evidence files:
- The earlier base-only pass `slmcmp-<ds>-dirichlet_a05-base-max7-2026-11-28.json` is **excluded**: it ran before the interleaved base/tuned campaign and had no tuned partner.
- All 24 included SLM runs have 0 fallback decisions, so no SLM step came from the default order the fixed arm uses. The count is reported per run.

**What the comparisons mean:**
- Tuned and greedy have the same information. Tuned against greedy tests whether the SLM adds anything over a static order. In the collected runs the tuned SLM chose topology, NAS, aggregation in 12 of 12 runs, which is the greedy order.
- Tuned against rules and tuned against fixed or random test the value of that information against expert knowledge and against no knowledge.

**In-sample information (stated plainly):**
- The teacher priors, and so the tuned SLM's training data and the greedy arm, come from the `fair-*` runs on MNIST, Fashion-MNIST and FEMNIST.
- Those runs used the **same seeds (17, 42, 2026) and so the same Dirichlet partitions** as 9 of the 12 evaluation cells. Only the training budget differed (10 × 5 vs. the per-dataset budget here).
- For greedy and tuned, those 9 cells are therefore in-sample. CIFAR-10 was held out from the teacher, so its 3 cells are the only clean cells.
- **Informed arms:** greedy, tuned. **Uninformed arms:** base, rules, fixed, random.
- **Rules for claims:**
  - Informed vs. uninformed pairs:
    - tuned vs. base, rules, fixed, random;
    - greedy vs. base, rules, fixed, random.
  - Holm correction runs over all 9 comparisons (each paired over 12 cells). The p-values of the 5 informed-vs-uninformed pairs are reported as **in-sample** and are not used for any claim; only the 4 same-information pairs are.
  - Out-of-sample evidence for those pairs is the 3 CIFAR-10 cells, shown descriptively with effect sizes and no test. The headline "fine-tuning helps" (tuned vs. base) is therefore stated only as in-sample (12 cells) plus a held-out descriptive CIFAR-10 result.
  - Claims may use the p-values of pairs at the same information level: base vs. rules, fixed, random (uninformed), and tuned vs. greedy (informed).

**Expert rules** (`supervisor_policy.py`, `policy_decision`), fixed before this campaign:
1. **First step from the data distribution.** Under non-IID data, decentralized SGD is slowed by the consensus distance between peers, which the topology controls (Koloskova et al., ICML 2020; Kong et al., ICML 2021). So start with the communication family: topology, aggregation, sync, APG. Under IID data, start with the model family: NAS, HPO.
   - Every campaign split is Dirichlet, so the IID branch is never used here.
2. **Feedback.** If the last measured step gained at least 1 point, continue in its family; otherwise switch family.
   - If the last step's measurement failed, go back to rule 1.
   - The 1-point threshold is a design parameter, not from the literature. It is about twice the 0.5-point accept tolerance, so only a gain clearly above run-to-run noise counts as evidence that a family helps.

**Budget and pruning:**
- Policy arms never prune, even when the target is met. They finish when no search step fits the budget. No SLM run under the 7-experiment cap pruned.
- A measured search step starts only if 2 experiments remain, so it never overruns the cap. In the 24 collected SLM runs the third measured step always started with 5 of 7 experiments used, so this guard changed nothing they saw.
- The experiment count per run is reported (fixed uses 6).

## Campaign

```
python scripts/slm_compare_campaign.py --splits dirichlet_a05 --arms fixed random rules greedy --max-experiments 7
python scripts/slm_compare_campaign.py --splits dirichlet_a05 --seeds 42 --arms tuned --max-experiments 7 --tag drift-2026-12
```

- The backend must be restarted from the committed code first. Before any run, for every arm, `paper_campaign.py` checks four things:
  - `/openapi.json` has `decision_policy`;
  - the checkout has no uncommitted or untracked code (evidence files excluded);
  - `/api/supervisor/version` reports the same clean commit;
  - the progress file holds no runs of another policy.
- The commit is stored in the progress file and in every run's state.
- The second command re-runs the tuned SLM on all 4 datasets (seed 42) into separate `...-max7-drift-2026-12` files, without touching the original evidence.

## Drift control

The SLM arms ran from 2026-11-28 to 2026-12-03 on the shared Wi-Fi cluster; the policy arms run about a week later.
- **Primary control:** every arm trains the identical baseline configuration per (dataset, seed).
  - Per cell, take the mean `baseline_training` test accuracy of the 4 new policy runs and subtract the mean of the base and tuned runs' baselines.
  - The 4 policy arms are pooled for the pass decision and also shown one by one.
- **Pass (equivalence):** TOST at α = 0.05 with margin ±0.5 points; that is, the whole **90% CI** of the mean paired difference over the 12 cells lies within ±0.5. The same convention (TOST α = 0.05, 90% CI) is used for every equivalence test in this plan.
- **Secondary control:** the 4 tuned drift cells against the original tuned cells.
- **If the control fails:** re-run the base and tuned arms for the affected datasets, interleaved with a policy arm, and compare only the interleaved runs.

## Analysis (fixed in advance)

**Primary metric:**
- The gain of the run's best model over the run's own baseline, in points of global test accuracy.
- The model is **selected by validation accuracy** (`best_validation_accuracy`) and only *reported* on the test split. It is never the maximum over test accuracies, and never the deployed (possibly pruned) model.
- Absolute test accuracy is secondary.

**Pairing:** by (dataset, seed), 12 cells per arm. CIFAR-10 cells are also shown separately.

**Comparison family (9):**
- each of greedy, rules, fixed, random against tuned and against base (8);
- base against tuned (1).

**Tests:**
- **Primary:** paired t-test, Holm-corrected over the 9.
- **Sensitivity check:** Wilcoxon signed-rank, not used for claims.
- Each comparison reports the mean paired difference with a 95% bootstrap CI (10,000 resamples).

**Non-significance:**
- p > 0.05 is not evidence of equivalence.
- The minimum detectable effect, with n = 12, 80% power and the observed SD of the paired difference at the 7-experiment cap (1.70 points):
  - at α = 0.05 unadjusted: about 0.89 × SD ≈ **1.5 points**;
  - at the Holm-adjusted level of the smallest p (α ≈ 0.0056): about 1.3 × SD ≈ **2.2 points**.
- Smaller differences are reported as undetectable, not as "equal".
- **Tuned against greedy (the key question):**
  - **Primary criterion: decision-level agreement.** For each cell: are the same 3 steps chosen, and in the same order? Report the agreement rate over 12 cells.
    - This is settled by construction: greedy is deterministic, and the collected tuned runs all used its order (topology, NAS, aggregation, 12 of 12).
    - If the agreement is 12 of 12, accuracy differences between the two arms measure only training noise and drift, not the SLM. The conclusion is then "on these cells the fine-tuned SLM behaves as the static order learned from the same data". That conclusion is reported as it is.
    - If the agreement is below 12 of 12, compare accuracy on the disagreeing cells, descriptively.
  - **Secondary: TOST** with margin ±1 point (α = 0.05, 90% CI).
    - Because agreement is 12 of 12, the 12 greedy-minus-tuned accuracy differences are themselves repeat runs of one configuration, a noise-plus-drift estimate. The TOST SD is taken from these 12 differences pooled with the 4 tuned drift cells. This choice is fixed now.
    - Expected power: at SD 1.70 the 90% CI half-width at n = 12 is about 1.796 × 1.70 / √12 ≈ 0.88. So TOST can pass only if the observed mean difference is below about 0.12, and it is expected to be **inconclusive**.
    - Pre-specified wording if it fails: "equivalence within ±1 point could not be shown at n = 12; the data neither show a difference nor rule one out".

**Decision quality:**
- gain of the first chosen step;
- share of measured steps reverted;
- experiments used;
- step-set and step-order agreement of each arm with each SLM arm.

**Heuristic estimate (not a bound):** the 3-step subset with the largest sum of measured single-step gains.
- Gains are measured after different preceding steps and are not additive, so this is only an estimate of how much better step choice could do.

**Time:** decision latency (SLM calls) is reported separately from training time. Policy arms make no SLM calls.

## Limitations

- With 7 experiments only 3 measured steps fit, so the decision is choosing and ordering 3 of about 6 steps.
- The random arm has one draw per cell, so its mean over 12 cells has high variance. It shows typical uninformed choice, not the expected value over all sequences.
- n = 12 cells per arm, with Dirichlet α = 0.5 only. The priors also exist for α = 0.1 and 0.9; with this week's time cap only α = 0.5 is run.
- The fixed arm is the system default, not a tuned baseline. It uses 6 of 7 experiments and never reaches topology, the step with the largest prior. Results always show experiments used next to the gain.
- Code version covers the backend, `common/`, `config/` and `scripts/`. The master and worker programs on the Jetsons (`master/`, `worker/`, copied by scp) and the Ollama model digests are not checked automatically. `git log` shows no change to `master/`, `worker/`, `common/` or `config/` since 2026-11-28.
- Code version: the backend records the commit it was started from (and whether it had uncommitted changes) in every run's state. The campaign refuses to start from a tree with uncommitted changes.

---

# Literature baselines: base SLM vs. published methods, at an equal budget

Written 2026-12-07, before any run of these arms. The user chose the **base SLM** (`qwen3.5:4b`) as the
SLM arm, and asked that every arm get **the same budget and setup**. The tuned SLM is reported as secondary
(it repeats the greedy order, see above).

## What is the same for every arm

- Datasets MNIST, Fashion-MNIST and FEMNIST; seeds 17, 42 and 2026; Dirichlet α = 0.5; 8 Jetson workers.
- The same rounds × local epochs per dataset, from the same installed initial weights.
- **Budget: the baseline plus 3 full-budget trainings.** That is what every 7-experiment base-SLM run used.
  Hyperband spends the same 3 full trainings' worth of rounds on shorter trainings.
- The run's model is chosen by global validation accuracy among its full-budget trainings, and reported on
  the global test split.
- The same backend commit. Every arm is run **interleaved** in one campaign, including a fresh base-SLM arm.
  The arm order alternates by seed.
- The same telemetry for the LLM arms: workers ready and minimum free memory.
- No arm sees priors from other runs. All are uninformed, like the base SLM.

## Arms

| Arm | Source | What its 3 trainings are |
|---|---|---|
| **base** | this system (`qwen3.5:4b`) | 3 search steps, each followed by a measured training (plus their short sweeps) |
| **maestro_llm** | FL-MAESTRO multi-agent LLM (Wu et al., arXiv 2608.20518), on the same `qwen3.5:4b` | 3 configurations chosen by their topology, aggregation and resource agents and coordinator |
| **maestro_rules** | FL-MAESTRO RuleBasedJoint (their code) | their configuration, then 2 lr × batch tunings (TPE), structure fixed |
| **bo_tpe** | TPE (Bergstra et al., NeurIPS 2011; Optuna) | 3 model-guided configurations |
| **config_random** | random search (Bergstra and Bengio, JMLR 2012) | 3 random configurations |
| **hyperband** | Hyperband (Li et al., JMLR 2017) | 6 configurations at ⌈R/9⌉ rounds → best 2 at ⌈R/3⌉ → best 1 at R |
| **topo_ring** | Koloskova et al., ICML 2020; Kong et al., ICML 2021 | bidirectional ring with uniform weights, sync; then 2 lr × batch tunings |
| **topo_complete** | same papers | complete graph (mesh) with uniform weights, sync; then 2 lr × batch tunings |
| **fedprox** | FedProx (Li et al., MLSys 2020) | baseline structure with μ = 0.01; then 2 TPE tunings of μ ∈ {0.001, 0.01, 0.1, 1} × lr × batch |

**Configuration space** (bo_tpe, config_random, hyperband, and the tuning trials):
- topology {directed ring, bidirectional ring, mesh, chain, star};
- aggregation {FedAvg, uniform, Metropolis, trimmed mean};
- sync {sync, semi-sync, async};
- learning-rate factor {0.3, 1, 3};
- batch size {32, 64}; CIFAR-10 keeps its batch size.

These are the values the base SLM's sweeps and HPO grid can reach, except NAS architectures and the learned
topology.

**Determinism:**
- Seeds come from sha256(dataset, split, seed, trial). Optuna is rebuilt from the run's history at each
  decision, so a restart repeats the same proposal.
- TPE has `n_startup_trials = 1` (the first observation is the baseline, or the method's own configuration)
  and `multivariate = True`.
- A proposal that was already trained is redrawn.

**Mappings, stated in the paper:**
- **FL-MAESTRO rules:**
  - RuleBasedJoint: hierarchical if a client can aggregate and bandwidth < 5 Mbps; ring if < 3; else star.
    Epochs 2 / 4 / 5 by battery.
  - Jetsons are mains-powered, so battery = 1.0 and the run's epochs are kept.
  - Their one-aggregator hierarchy is a star here. Their ring is the directed ring. Data-size weighting is
    FedAvg. Rounds are synchronous.
  - The bandwidth is measured once on the idle cluster with iperf3: the mean of each worker's TCP throughput
    to the master, 10 s each. It is committed with the evidence.
  - ResourceAware equals the star on mains power when bandwidth ≥ 10 Mbps, so it is not run separately.
    Below 10 Mbps it needs update compression, which this testbed lacks, and that is stated.
- **FL-MAESTRO LLM:**
  - One decision per trial, not per round. A configuration here is trained for the whole run, and the base
    SLM also decides between trainings.
  - The resource agent chooses sync mode, lr factor and batch size, because epochs are fixed by the budget
    and there is no battery or compression.
  - Prompts are shortened to fit the 4,096-token context. Their objectives, rules, the debate with
    D_max = 2 and early stop, and the confidence × expected-gain conflict rule are kept.
  - A non-LLM validator repairs illegal values to the dimension owner's value, else their safe default
    (star, data-size weighting).
  - Every call, repair and latency is logged.
  - The agents do not see the bandwidth, because the base SLM does not.
- **FedProx:**
  - The proximal term μ/2‖w − w_round-start‖² is applied as a decoupled step after every batch,
    w ← w − lr·μ·(w − anchor), outside the adaptive optimizer, as in decoupled weight decay.
  - With SGD this equals FedProx. With Adam it is the decoupled variant, and that is stated.
  - The worker change is tested against TensorFlow 2.15. The Jetsons run 2.15.0.
- **Literature topologies:** their ring and complete-graph experiments use uniform mixing weights (1/3 on a
  ring) and synchronous rounds.

## Campaign (after the running baseline campaign ends)

1. Merge the branch and deploy the master and workers (FedProx needs the new worker code).
2. Restart the backend.
3. Measure the bandwidth.
4. Run:

```
python scripts/slm_compare_campaign.py --splits dirichlet_a05 --datasets mnist fashion_mnist femnist \
    --arms base maestro_llm maestro_rules bo_tpe config_random hyperband topo_ring topo_complete fedprox \
    --max-experiments 7 --tag interleaved-2026-12 --link-bandwidth-mbps <measured>
```

- 9 arms × 3 datasets × 3 seeds = **81 runs, about 65–70 h**.
- MNIST finishes first, then Fashion-MNIST, then FEMNIST. CIFAR-10 is not run this week.

## Analysis (fixed now)

- **Primary metric:** the gain of the validation-selected model over the run's own baseline, in points of
  global test accuracy.
- **Family (8):** base vs. each other arm, paired over the 9 (dataset, seed) cells.
  - Test: paired t-test, Holm-corrected over the 8.
  - Wilcoxon signed-rank is a sensitivity check.
  - Each comparison reports the mean paired difference and a 95% bootstrap CI (10,000 resamples).
- **Minimum detectable effect** (n = 9, 80% power, SD 1.70):
  - about 1.8 points unadjusted;
  - about 2.6 points at the smallest Holm level (α ≈ 0.006).
  - Smaller differences are reported as undetectable, not as "equal".
- **Also reported:**
  - absolute test accuracy;
  - wall-clock minutes per run, with the SLM's and agents' decision latency separately;
  - LLM calls per run for base and maestro_llm;
  - the configurations each arm reached;
  - the earlier base runs vs. the interleaved ones (drift).
- **Claims:**
  - "The base SLM beats the published methods" needs a significant Holm-adjusted win over each of them.
  - Otherwise the result is reported arm by arm, losses included, in one table.
- FL-MAESTRO's own numbers (simulator, 30 clients, CIFAR-10, best-over-rounds accuracy) are cited as context
  only, never in a table with ours.

## Limitations

- **FL-MAESTRO's methods target battery- and bandwidth-limited clients.** On mains-powered Jetsons on one
  Wi-Fi network their resource rules have little to act on. The ports test their decision logic here, not
  their setting.
- **The configuration space excludes NAS architectures,** which the base SLM can reach. This favours the SLM
  arm when NAS helps, and it is stated.
- **The base SLM's sweeps are extra compute** on top of its 4 trainings (short topology, HPO and NAS
  candidate runs). Wall-clock is reported for every arm so this is visible.
- **Sample size:** n = 9 cells, α = 0.5 only, one draw per cell for the randomized arms.
