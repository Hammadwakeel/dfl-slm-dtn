# SLM Agent, direct configuration: design and analysis plan

Written 2026-12-10, before any run of this variant. The analysis is fixed now. Every cell is reported,
including cells where the variant loses.

## Why

The cost-aware SLM agent (`docs/cost-aware-plan.md`) reached the SLM agent's accuracy at 15% of its data.
Its wall-clock, however, stayed at about 2× the complete graph's (50 vs 23 minutes per run), because its
steps are search procedures: NAS search, an HPO search and a topology sweep, each with its own trainings.

The operator's direction (2026-12-10): no sweeps at all. The SLM decides the topology and the other settings
itself, and the method must be cost-effective with the highest accuracy.

## The variant (decision policy `slm_direct`)

1. **No search procedure.**
   - **Not used:** NAS search, HPO search, topology, aggregation and sync sweeps.
   - **Per trial:** the SLM (base Qwen3.5 4B, the same on-device model) answers once with a whole
     configuration or with "finish".
2. **What it chooses.**
   - **Model:** small (the run's baseline) or large.
   - **Topology:** directed_ring, chain, star, bidirectional_ring, exponential or mesh.
   - **Aggregation:** fedavg, uniform, metropolis or trimmed_mean.
   - **Sync mode:** sync, semi_sync or async.
   - **Learning-rate factor:** 0.3, 1.0 or 3.0.
   - **Batch size:** 32 or 64.
3. **The large model** is a fixed 3-block CNN (16-64-64 channels, kernel 5; 133k parameters on FEMNIST).
   - **Where it comes from:** the NAS of earlier SLM agent runs selected this architecture on every
     dataset, on validation data. Here it is one fixed menu option, not searched.
   - **Disclosure:** this is prior knowledge from earlier runs on the same datasets. The paper must say so.
4. **What the SLM sees** at each decision:
   - the task;
   - every measured configuration, with its validation accuracy, the data it sent (MB) and its minutes;
   - a table of the data one trial would send, for each model and topology.
5. **The prompt** states:
   - the objective: the highest validation accuracy, and the cheaper configuration within 0.005;
   - two literature facts:
     - sparse graphs lose accuracy under non-IID data (Koloskova et al., ICML 2020);
     - the exponential graph mixes almost as fast as the mesh at less than half its data (Ying et al.,
       NeurIPS 2021);
   - a strategy: try the most promising configuration first, then a cheaper or better-tuned variant.
6. **Budget.**
   - **Trainings:** the baseline plus at most 3 trainings, the same as every literature arm.
   - **Early finish:** the SLM may finish after trial 1.
7. **int8 exchange.** Every training after the baseline exchanges int8 weights. The baseline stays
   float32, as in every arm.
8. **Selection.**
   - **Run's model:** the trial with the best global validation accuracy.
   - **Test accuracy:** reported only for that model.
9. **Repairs.**
   - **Illegal value:** replaced by the baseline's value (logged).
   - **Repeated configuration:** the SLM is asked once more.
   - **SLM unreachable:** the baseline's configuration is trained (logged as a fallback).

## Runs

- **Cells:** MNIST, Fashion-MNIST and FEMNIST × seeds 17, 42 and 2026, Dirichlet α = 0.5.
- **Command:** `slm_compare_campaign.py --arms slm_direct --max-experiments 7 --tag interleaved-2026-12`.
- **Order:** seed 17 of all three datasets first (development check), then seeds 42 and 2026.

### Development check

- **What is inspected:** only the decisions, validation accuracy and cost of the seed-17 runs. Test
  accuracy is not inspected before all 9 runs are done.
- **One further fix** may be made if the variant clearly fails on validation evidence. It is written here
  first, and the seed-17 runs are re-run.

### Prompt probes before the runs (no training)

- **First prompt** (the literature facts and the strategy were not yet in it): on the FEMNIST state after
  the baseline, the SLM chose the large model on the directed ring.
- **Final prompt:** the SLM chose the large model on the exponential graph (lr ×3, batch 64), 3 of 3 times.

### Development log

**Iteration 1** (commit e635c4b) ran FEMNIST and Fashion-MNIST seed 17 (tag `-dev1`). The MNIST seed-17 run
was stopped before its first decision. Only validation and cost were inspected.

| Cell (seed 17) | Direct agent | Complete graph | Cost-aware SLM agent |
|---|---|---|---|
| FEMNIST: best val, data, wall-clock | 0.8103, 0.147 GB, 26.2 min | 0.8138, 0.356 GB, 26.4 min | 0.8317, 0.295 GB, 52.5 min |
| Fashion-MNIST: best val | 0.8931 (finished after 2 trials) | 0.8950 | 0.9163 |

- **Choices:** every trial used the large model on the exponential graph. The SLM never measured the mesh.
- **Cost and wall-clock:** both targets were met.
- **Accuracy target:** missed. Validation was below the complete graph in both cells.
- **The prompt's claim was wrong for this testbed.** It said that the exponential graph "mixes almost as fast
  as the mesh". In the cost-aware runs, the mesh was about 2 points more accurate on FEMNIST with the same
  model.
- **The SLM misread a result.** Its rationale for FEMNIST trial 3 credited a learning-rate change that
  trial 2 had not made.

**Fix (one, as allowed).** Two prompt changes, before the seed-17 runs are repeated:

1. **Topology facts and strategy.**
   - **Facts:** the mesh mixes best. The exponential graph sends 3/7 of the mesh's data but mixes more
     slowly, and whether it loses accuracy depends on the task.
   - **Strategy:** first measure the most promising configuration on the densest graph, then test a cheaper
     graph or a tuning change, one change at a time.
2. **Change labels.** Each measured trial is labelled with the settings it changed against the best so far
   and the accuracy difference, and the best accuracy so far is stated.

Probe after the fix: on the FEMNIST state after the baseline, the SLM chose the large model on the mesh, 3 of
3 times.

## Analysis (fixed now)

The comparison set is the same 9 cells of:
- the SLM agent;
- the cost-aware SLM agent;
- the 8 literature arms;
- the int8 complete-graph control (FEMNIST seed 17 only).

1. **Accuracy against each literature arm.**
   - **Metric:** gain over the run's own initial model.
   - **Tests:** paired t-test with Holm over the 8 arms, Wilcoxon, and a 95% bootstrap CI. This is the method
     of `scripts/literature_stats.py`.
2. **Cost against the complete graph and FL-MAESTRO LLM agents:** data sent, wall-clock and peer waiting per
   run, paired t-test and Wilcoxon.
3. **Against the SLM agent and the cost-aware SLM agent:** paired difference in gain and cost, with 95% CI
   (descriptive).
4. **Claims.**
   - **"Cost-effective":** mean data sent and mean wall-clock are ≤ those of the complete graph and the
     FL-MAESTRO LLM agents, **and** the mean gain is ≥ every literature arm's.
   - **"Better than arm X":** needs Holm significance against X.
   - **Pareto-optimal (accuracy vs data):** no arm has both higher mean accuracy and lower mean data.
5. **int8 disclosure.** The literature arms exchange float32. The report also gives the int8 complete-graph
   control.

## Result (9 runs, 2026-12-10)

Full analysis: `docs/evidence/direct-stats-interleaved-2026-12.md` (generated by `scripts/direct_stats.py`).

| Arm | Gain (pts) | Test acc (%) | Data (GB) | Wall-clock (min) | Peer wait (worker-min) |
|---|---:|---:|---:|---:|---:|
| SLM Agent (direct) | 10.55 | 90.83 | 0.14 | 17.7 | 18.9 |
| SLM Agent | 9.89 | 90.23 | 0.97 | 60.8 | 79.2 |
| SLM Agent (cost-aware) | 9.48 | 90.13 | 0.15 | 50.0 | 51.3 |
| Complete graph | 9.28 | 89.57 | 0.22 | 22.6 | 34.2 |
| FL-MAESTRO LLM agents | 8.21 | 89.14 | 0.22 | 27.6 | 27.8 |

- **Gain (primary):** Holm-significant over 6 of 8 literature arms. Not significant against the complete graph
  (+1.27, p_Holm = 0.054) or Hyperband (+3.59, p_Holm = 0.054).
- **Test accuracy (secondary):** Holm-significant over all 8 arms, ahead in 9/9 cells against each.
- **Cost:** lower than the complete graph and the FL-MAESTRO LLM agents in data (0.65×), wall-clock
  (0.78× and 0.64×) and peer waiting; every paired test p < 0.01.
- **Pre-registered claims:** "cost-effective" **met**; **Pareto-optimal** on accuracy vs. data.
- **Against the SLM agents (descriptive):**
  - vs. the SLM agent: +0.65 gain (CI −0.36 to +1.69), at 0.15× its data and 0.29× its wall-clock;
  - vs. the cost-aware agent: +1.07 gain (CI +0.16 to +2.03), at the same data and 0.35× its wall-clock.
- **Behaviour:** in every run the SLM chose the large model on the mesh first, ran one more trial and then
  finished (3 experiments per run). In 8 runs the second trial changed one setting; in MNIST seed 2026 it
  changed two (learning rate and batch size), against the prompt's one-change strategy.
- **Disclosed:** one test-accuracy log line (Fashion-MNIST seed 42) was seen during the campaign. It affected
  no decision; the prompt and analysis were fixed.
