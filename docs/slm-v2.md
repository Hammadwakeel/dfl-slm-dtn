# SLM v2: diagnosis, changes and pre-registered evaluation

Written 2026-12-08, before any v2 run. This plan is fixed before v2 data exists.

## 1. Diagnosis (development data: MNIST, literature campaign `interleaved-2026-12`)

On MNIST (α = 0.5, budget 7, seeds 17/42/2026), the base SLM reached 96.22 % mean best test
accuracy. The complete-graph baseline reached 98.64 % and FL-MAESTRO's agents reached 98.56 %.
Both of those arms trained on `mesh` (the complete graph). The base SLM never did.

1. **The sweeps optimized a different objective than the run.**
   - The sweep tools (`optimize_topology`, `optimize_aggregation`, `optimize_sync`) select by
     the quality-gated reward v2: 0.5 quality, 0.2 learning speed, 0.15 bandwidth
     efficiency, 0.15 wait efficiency.
   - The bandwidth and waiting terms favour sparse graphs.
   - In **5 of 5** sweeps of the base SLM's MNIST runs, the selected candidate was not the
     one with the highest mean worker validation accuracy:

     | Sweep | Reward chose | Most accurate |
     |---|---|---|
     | Topology, seed 42 | chain, 0.9803 | mesh, 0.9866 |
     | Aggregation, seed 17 | trimmed_mean, 0.9717 | fedavg, 0.9764 |
     | Aggregation, seed 42 | trimmed_mean, 0.9813 | metropolis, 0.9814 |
     | Aggregation, seed 2026 | fedavg, 0.9795 | trimmed_mean, 0.9812 |
     | Sync, seed 17 | semi_sync, 0.9760 | sync, 0.9796 |

   - The run's goal, and the metric of every compared arm, is validation accuracy.
2. **The SLM had no evidence on which step tends to help.** In all 3 seeds it chose `run_nas`
   first. It chose the topology sweep in only 1 of 3 seeds, although topology had the largest
   measured gain on this split in the earlier pilot runs (+6.1 points, against +3.4 for NAS).

## 2. Changes (goal field `slm_version: 2`; v1 stays the default and is unchanged)

1. **Objective-aligned sweeps.**
   - Each sweep keeps the candidate with the highest mean final-round worker validation
     accuracy. This is the same metric that `measure_step` and the selection rule use.
   - The reward's choice is still recorded (`reward_selected`).
   - The three sweep tool descriptions say how they select.
2. **Cluster history in the prompt.**
   - The state shows `history_mean_gain_points`: the mean measured gain of each step on the
     run's split, from the pilot runs of November 2026 (before this study).
   - These are the same priors that the `greedy` control policy and the fine-tuning teacher
     used. They do not include any run of the literature campaign.

Nothing else changes: the base model (qwen3.5:4b), the system prompt, the budget (baseline + 3
measured steps), the accept or revert rule and the selection by validation accuracy all stay
the same.

## 3. Evaluation (pre-registered)

- **Arm `base_v2`.**
  - Fashion-MNIST and FEMNIST, α = 0.5, budget 7.
  - Seeds 17, 42 and 2026: the same seeds, shards and initial weights as the campaign.
  - Tag `v2`.
- **Held-out data.** MNIST was used for the diagnosis, so it is development data. v2 MNIST runs
  are reported as development results only. The confirmatory comparison uses
  **Fashion-MNIST and FEMNIST only**.
- **Drift control.** The v2 runs happen after the campaign, so the strongest MNIST baseline
  (`topo_complete`) is re-run on the held-out cells, interleaved with `base_v2`, with the same
  tag. If `topo_complete` moves by more than the MDE, the v2 comparison is reported with that
  caveat.
- **Primary analysis** (same as `docs/baselines-plan.md`):
  - metric: the gain of the validation-selected model over the run's own baseline;
  - test: `base_v2` against each of the 8 literature arms over the 6 held-out cells, paired
    t-test with Holm correction;
  - checks: Wilcoxon signed-rank test as a sensitivity check, and bootstrap 95 % CIs.
- **Secondary analysis:** `base_v2` against `base` (v1) on the same cells.
- **Reporting.** v1 and v2 are both reported, whatever the outcome. The diagnosis above is
  reported as the reason for v2.

## 4. Limitations

- Six held-out cells give low power: the MDE is about 2.6 points at the Holm-adjusted α.
- v2 uses priors from earlier runs on the same cluster. A new cluster would start without them,
  or would use v1's behaviour until it has history.
