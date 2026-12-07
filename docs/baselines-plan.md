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

# Literature baselines: base SLM vs. FL-MAESTRO rules, TPE and random configuration search

Written 2026-12-07, before any run of these arms. The user chose the **base SLM** (`qwen3.5:4b`) as the
SLM arm for this comparison; the tuned SLM is reported as secondary (it repeats the greedy order, see above).

## Arms

| Arm | What it decides | Full trainings | Source |
|---|---|---|---|
| **base** (SLM) | 3 search steps, each followed by a measured training | 4 (+ 3 short sweeps) | this system |
| **maestro_rules** | one configuration from FL-MAESTRO's RuleBasedJoint | 2 (baseline + 1) | ported from `src/baselines/rule_based.py` |
| **bo_tpe** | 3 configurations, proposed by TPE from the measured ones | 4 (baseline + 3) | Optuna `TPESampler` (Bergstra et al., 2011) |
| **config_random** | 3 configurations drawn uniformly | 4 (baseline + 3) | random search (Bergstra and Bengio, 2012) |

All arms keep the shared setup above: datasets, seeds, Dirichlet α = 0.5, rounds × local epochs per dataset,
installed initial weights, global validation for selection, global test for reporting. Every configuration a
literature arm trains uses the baseline's rounds × local epochs (`ablation_training`), so each trial is an
equal-budget measurement like the SLM arm's `measure_step`. Code: `supervisor_policy.py`, `CONFIG_POLICIES`.

**FL-MAESTRO port** (Wu et al., arXiv 2608.20518; code github.com/denoslab/FL-MAESTRO, MIT). The paper gives
one line per baseline; the rules come from their code.
- RuleBasedJoint: hierarchical if a client can aggregate and mean bandwidth < 5 Mbps; ring if < 3 Mbps; else
  star. Local epochs 2 / 4 / 5 for battery < 0.3 / < 0.6 / otherwise. All clients; data-size weighting.
- Mapping to this testbed, fixed now:
  - Jetsons run on mains power, so battery = 1.0 and the run's local epochs are kept. Every Jetson can aggregate.
  - Their hierarchical topology with one aggregator and all others as its children is a star here.
  - Their ring averages sequentially along one order, so it maps to the directed ring.
  - Data-size weighting is FedAvg. Their rounds are synchronous (`sync`).
  - The learning rate and batch size are the baseline's.
- ResourceAware (star; epochs = battery × 10; compression = bandwidth / 10) on mains power gives star with the
  run's epochs (capped to keep the common budget). This testbed has no update compression. If the measured
  bandwidth is ≥ 10 Mbps, compression is 1.0 and ResourceAware equals RuleBasedJoint's star, so it is not run
  separately. Below 10 Mbps it cannot be ported, and that is stated.
- **Bandwidth input:** measured once on the idle cluster before the campaign: mean TCP throughput from each
  worker to the master (10 s per worker). The value and method are committed with the evidence, and the
  campaign passes it to every `maestro_rules` run.
- FL-MAESTRO's LLM method (multi-agent, per-round client selection and per-client epochs and compression) is
  not run. This system has no per-client resource controls, and their numbers come from a simulator with 30
  clients and best-over-rounds accuracy. Their results are cited as context only, never in a table with ours.

**TPE and random search:**
- Space: topology {directed ring, bidirectional ring, mesh, chain, star} × aggregation {FedAvg, uniform,
  Metropolis, trimmed mean} × sync {sync, semi-sync, async} × learning-rate factor {0.3, 1, 3} × batch size
  {32, 64}. CIFAR-10 keeps its deployed batch size. These are the values the SLM arm's sweeps and HPO grid can
  reach, except NAS architectures and the learned topology, which need their own search procedures.
- The baseline is the first observation. TPE uses `n_startup_trials = 1` and `multivariate = True`, so all 3
  trials are model-guided. Random search uses `RandomSampler`.
- Seeds come from sha256(dataset, split, seed, trial). The sampler is rebuilt from the run's history at each
  decision, so a backend restart repeats the same proposal. A proposal that was already trained is redrawn.
- Neither arm sees priors from other runs. Like the base SLM, they are **uninformed** arms.

## Budget and fairness

- **Equal compute:** bo_tpe and config_random get the same 4 full trainings as a 7-experiment base-SLM run.
  The SLM arm also runs 3 short sweeps (topology candidates, HPO candidates, NAS search), which give it extra
  information at extra cost.
- maestro_rules trains a single configuration, as in its source. Its comparison is at unequal compute.
- **Wall-clock minutes per run** are reported for every arm next to the gain.
- **Drift and code version:** the base arm is **re-run interleaved** with the three new arms, on the same
  backend commit, into `slmcmp-<ds>-dirichlet_a05-base-max7-interleaved-2026-12.*`. The arm order
  alternates by seed, as in every campaign. The earlier base runs are reported for consistency only.

## Campaign (after the running baseline campaign ends)

```
python scripts/slm_compare_campaign.py --splits dirichlet_a05 --datasets mnist fashion_mnist femnist \
    --arms base maestro_rules bo_tpe config_random --max-experiments 7 --tag interleaved-2026-12 \
    --link-bandwidth-mbps <measured>
```

- 4 arms × 3 datasets × 3 seeds = 36 runs, about 28 h.
- CIFAR-10 (12 more runs, about 30 h) only if the cluster is free afterwards. It is reported separately and is
  not part of the test family below.

## Analysis (fixed now)

- **Primary metric:** as above. The gain of the validation-selected model over the run's own baseline, in
  points of global test accuracy. For the literature arms the candidates are the baseline and their trials.
- **Family (3):** base vs. maestro_rules, base vs. bo_tpe, base vs. config_random. Each comparison is paired
  over the 9 (dataset, seed) cells. Test: paired t-test, Holm-corrected over the 3. Wilcoxon signed-rank is a
  sensitivity check only. Each comparison reports the mean paired difference and a 95% bootstrap CI.
- **Minimum detectable effect** (n = 9, 80% power, SD 1.70 as above):
  - about 1.8 points unadjusted;
  - about 2.2 points at the smallest Holm level (α ≈ 0.017).
  - Smaller differences are reported as undetectable.
- **Secondary, descriptive:**
  - tuned vs. the three arms;
  - wall-clock;
  - the configurations each arm reached;
  - the old base runs vs. the interleaved ones.
- **Claims:**
  - "The base SLM beats configuration search" needs a significant Holm-adjusted win over **both** bo_tpe
    and config_random.
  - A loss or a non-significant result is reported in the same table.

## Limitations

- The FL-MAESTRO rules were written for battery- and bandwidth-limited clients. On mains-powered Jetsons on
  one Wi-Fi network they reduce to a fixed topology, so they test the authors' rules here, not their testbed.
- The configuration space excludes NAS architectures, which the SLM can reach. This favours the SLM arm when
  NAS helps, and it is stated.
- n = 9 cells, α = 0.5 only, one random draw per cell.
