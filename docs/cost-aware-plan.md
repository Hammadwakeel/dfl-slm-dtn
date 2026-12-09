# Cost-aware SLM agent: design and analysis plan

Written 2026-12-09, before any run of the variant below. The analysis is fixed now. Every cell is reported,
including cells where the variant loses.

## Why

The SLM agent (base Qwen3.5 4B, evidence key `base`) has the highest accuracy of the 9 arms
(`docs/evidence/literature-stats-interleaved-2026-12.md`). It is also the most expensive
(`docs/evidence/literature-cost-interleaved-2026-12.md`):

| Arm | Data sent per run | Wall-clock per run |
|---|---:|---:|
| SLM agent | 0.97 GB | 61 min |
| Complete graph | 0.22 GB | 23 min |

### Where the SLM agent's 8.7 GB went (9 runs)

| Step | Share of data sent |
|---|---:|
| Measured trainings on the mesh | 36% |
| Aggregation sweeps | 26% |
| NAS federated finalist checks | 21% |
| Topology sweeps | 13% |
| Ring trainings and sync sweep | 4% |

### Wall-clock per run

| Step | Minutes |
|---|---:|
| NAS | 11.8 |
| Topology sweep | 10.4 |
| Aggregation sweep | 8.1 |
| 3 measurements | 15.6 |
| Baseline | 5.2 |
| Overhead | 9.7 |

### What the agent chose

- It ran NAS, then the topology sweep, in all 9 runs.
- Its third step was the aggregation sweep in 8 runs and the sync sweep in 1.
- The aggregation sweep changed validation accuracy by at most +0.4 points, and it was reverted once.
- It never chose HPO, although HPO exchanges no models.

## The variant

The variant is the same SLM, the same tools, the same 7-experiment fair budget and the same training budget
per dataset. The goal flag `cost_aware: true` switches on six changes:

1. **Objective.** The system prompt asks for the highest validation accuracy at the lowest communication and
   time: prefer a large expected gain per MB and per minute, and finish when the remaining steps are unlikely
   to repay their cost.
2. **Cost evidence.** The state shows the run's spent communication (MB) and minutes. It also shows an
   estimate for each allowed step, including that step's measurement.
   - Traffic = rounds × workers × mean out-degree × model size. The model is the run's current one.
   - Minutes come from the run's measured seconds per round.
3. **Early finish.** The run may finish before all 3 measured steps are used. In plain fair mode,
   `finish_workflow` is withheld while a search step is still available.
4. **Cheaper screening.** Sweep candidates train for 2 rounds instead of min(4, R). The NAS federated
   finalist check trains for 2 rounds instead of 5. Local epochs are unchanged in both.
5. **Cost-aware tie.** In the topology sweep, the candidates within the accept tolerance (0.005) of the most
   accurate one are treated as tied. The tie goes to the graph that sends the fewest models per round; on an
   exact cost tie, the current graph is kept.
6. **Cost-aware keep rule.** A measured change that sends more than 5% more data per round than the run's
   best must gain at least the tolerance (≥ best + 0.005). Any other change keeps the usual rule
   (≥ best − 0.005). A reverted change is never the run's result.

The model selection rules are the same as before:
- Every selection uses the global validation split.
- Test accuracy is reported only for the validation-best model.

## Runs

- **Cells:** 3 datasets (MNIST, Fashion-MNIST, FEMNIST) × seeds 17, 42 and 2026, Dirichlet α = 0.5.
- **Command:** `slm_compare_campaign.py --arms costaware --max-experiments 7 --tag interleaved-2026-12`.
- **Output:** `docs/evidence/slmcmp-<dataset>-dirichlet_a05-costaware-max7-interleaved-2026-12.*`.
- **Order:** seed 17 of FEMNIST, Fashion-MNIST and MNIST first, then seeds 42 and 2026.

### Development check

The first 3 runs (seed 17) serve as a development check.

- **What is inspected:** only their decisions, validation accuracy and cost. Test accuracy is not inspected
  before all 9 runs are done.
- **If the variant misses its cost target on validation evidence** (e.g. the agent still spends most of the
  traffic on low-value sweeps), one further fix may be made:
  - the fix is written into this file first, with the reason;
  - the 3 runs are re-run on the final code.
- **The runs of a discarded iteration** are kept under a `-dev<N>` tag and listed in the report. They are
  never pooled with the final variant.

### Development log

**Iteration 1** (commit 5b26b77) ran FEMNIST seed 17 (tag `-dev1`). Only validation and cost were
inspected.

| Metric | Iteration 1 | SLM agent, same cell |
|---|---:|---:|
| Data sent | 1.37 GB | 1.89 GB |
| Wall-clock | 62.0 min | 63.1 min |
| Peer waiting | 64.3 worker-min | 75.0 worker-min |
| Best validation | 0.8296 | 0.8356 |

- **Steps:** NAS (133k parameters), then topology (mesh), then the aggregation sweep (trimmed_mean, +0.0002).
- **Cost target:** missed. The agent still chose the aggregation sweep on the mesh, although it saw that
  step's cost.
- **Stopped:** the Fashion-MNIST seed-17 run of iteration 1, before its first decision.

**Fix 2.** The cost-aware agent is not offered the aggregation sweep while the run's topology is the mesh.

- **Reason:** on a complete graph every worker averages the same 8 models, so fedavg, uniform and
  Metropolis give the same average up to data-size weighting.
- **What it costs:** in iteration 1 the sweep and its measurement were 0.64 GB of the 1.37 GB, for
  +0.0002 validation accuracy.
- **Not changed:** the aggregation sweep is still offered on every other topology. Nothing else changes.
- **Runs:** the 9 runs are made with this code. Iteration 1 is reported as a development run and is not
  pooled with them.

**Iteration 2** (commit ec51d57, fix 2) ran FEMNIST seed 17 (tag `-dev2`). Only validation and cost were
inspected.

| Metric | Iteration 2 | SLM agent, same cell | Complete graph, same cell |
|---|---:|---:|---:|
| Data sent | 0.79 GB | 1.89 GB | 0.36 GB |
| Wall-clock | 56.5 min | 63.1 min | 26.4 min |
| Peer waiting | 47.6 worker-min | 75.0 worker-min | — |
| Best validation | 0.8316 | 0.8356 | 0.8138 |

- **Steps:** NAS (kept), HPO (lr 3e-3, reverted), topology (mesh, kept).
- **Where the data went:** each 15-round mesh training of the 133k-parameter NAS model sends 0.42 GB. That is
  more than a whole complete-graph run.
- **The operator's goal (2026-12-09):** the lowest cost of all arms with the highest accuracy. The bytes per
  message must shrink.
- **Stopped:** the Fashion-MNIST seed-17 run of iteration 2, during its NAS measurement.

**Fix 3.** The cost-aware agent's trainings exchange compressed weights over a sparser graph.

1. **int8 weights.** Every training after the baseline, every sweep candidate and the NAS finalist check
   exchange weights in per-tensor symmetric int8.
   - Each float32 tensor of 64 or more values is sent as int8 plus one float32 scale, about 4× fewer bytes.
     Smaller tensors stay float32.
   - The receiver restores float32 before aggregating, and its own model stays float32.
   - The baseline training stays float32, so the initial model every arm is measured against is unchanged.
2. **Exponential graph.** The topology sweep also measures the static exponential graph (Ying et al.,
   NeurIPS 2021): worker i sends to workers i+1, i+2 and i+4 (mod 8). That is 3 models per round instead of
   7 on the mesh.
   - With rule 5 above (a near-tie goes to the cheaper graph), the exponential graph replaces the mesh
     whenever its validation accuracy is within 0.005 of the mesh's.

**Not done: a NAS size cap.** It was considered and dropped on validation evidence:
- **It costs accuracy.** In iteration 1, the NAS candidates no larger than the baseline reached 0.26–0.28
  search accuracy, against 0.41 for the 133k model.
- **It is not needed for cost.** With int8 and the exponential graph, the 133k model sends about
  133k × 1 B × 3 ≈ 0.4 MB per worker per round. The baseline model on the complete graph sends about
  35.5k × 4 B × 7 ≈ 1.0 MB.

**Fairness.**
- **Only the cost-aware agent has these two options.** The literature arms exchange float32 on their
  published topologies.
- **The report separates the two sources of saving:**
  - **Bytes per message:** saved by int8.
  - **Messages and steps:** saved by the agent's choices.
- **Planned control run:** the complete graph with int8 (FEMNIST seed 17), as a check of how much int8
  alone gives a baseline.

**Iteration 3** (commit b9f49a0, fix 3) ran seed 17 of all three datasets. These are the final code's
runs: they are kept in the main evidence files and pooled with seeds 42 and 2026. Only validation and
cost were inspected.

| Cell (seed 17) | Data sent | Wall-clock | Peer waiting | Best validation |
|---|---:|---:|---:|---:|
| MNIST: variant / SLM agent / complete graph | 0.141 / 1.250 / 0.114 GB | 39.9 / 47.3 / 20.1 min | 32.4 / 67.9 / — | 0.9895 / 0.9908 / 0.9848 |
| Fashion-MNIST | 0.216 / 1.538 / 0.194 GB | 39.1 / 50.2 / 16.9 min | 26.4 / 45.3 / — | 0.9163 / 0.9163 / 0.8950 |
| FEMNIST | 0.295 / 1.890 / 0.356 GB | 52.5 / 63.1 / 26.4 min | 52.3 / 75.0 / — | 0.8317 / 0.8356 / 0.8138 |

- **Steps, all three cells:** NAS, topology sweep (mesh), HPO; all kept.
- **The exponential graph** was measured in every topology sweep and lost to the mesh by about 3 points
  of 2-round validation accuracy (MNIST 0.955 vs 0.985, FEMNIST 0.464 vs 0.495), so the near-tie rule did
  not apply.
- **Communication target:** met on validation evidence. Data sent is 86–89% below the SLM agent and
  within 0.03 GB of the complete graph (below it on FEMNIST).
- **Wall-clock:** still about 2× the complete graph. No further fix is made: the plan allows none, and
  the gap comes from the NAS and sweep steps themselves, not from a low-value step.

## Analysis (fixed now)

The comparison set is unchanged:
- the existing SLM agent runs;
- the 8 literature arms on the same 9 cells.

### Statistical tests

1. **Cost, against the SLM agent.** Paired over 9 cells, for each metric:
   - **Metrics:** communication (GB per run), wall-clock (minutes per run) and peer waiting (worker-minutes
     per run).
   - **Tests:** paired t-test and Wilcoxon signed-rank on the per-cell difference.
   - **Also reported:** the ratio of means.
2. **Accuracy, against each literature arm.**
   - **Metric:** gain over the run's own initial model, in test-accuracy points.
   - **Tests:** paired t-test with Holm over the 8 arms, Wilcoxon, and a 95% bootstrap CI (10,000
     resamples). This is the same family and method as `scripts/literature_stats.py`.
   - **Secondary metrics:** best test accuracy, macro-F1, worst class and worst worker.
3. **Accuracy, against the SLM agent.** Paired difference in gain, with 95% CI. This is descriptive: does
   the cost saving lose accuracy?

### Claims and what each needs

- **"Cost-effective":** the variant's mean communication and wall-clock are ≤ those of the complete graph
  and the FL-MAESTRO LLM agents (the two arms closest in accuracy), **and** its mean gain is ≥ every arm's
  mean gain.
- **"Better than arm X":** needs Holm significance against X.
- **Pareto front:** a figure of accuracy against communication per run, one point per arm (mean, with
  SD bars). The variant is called Pareto-optimal only if no arm has both higher mean accuracy and lower mean
  communication.

### Limitation

The variant's runs come one to two days after the literature arms, so the two are not interleaved.

- **Drift check:** one complete-graph run, FEMNIST seed 17, is repeated on the same day as the variant.
- **Reported:** its difference from the original run, as drift.
