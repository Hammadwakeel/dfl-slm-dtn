# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-06 19:43 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | fashion_mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fixed |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 77.88% ± 2.85 |
| Best model test accuracy | 86.51% ± 2.51 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.37% ± 1.51 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 78.47% | APG learned topology | learned | 69,770 | 88.17% ± 0.66% | n/a | 0 / 0 / 0 | 0.71 h |
| 17 | completed | 81.04% | APG learned topology | learned | 129,770 | 88.39% ± 0.96% | n/a | 0 / 0 / 0 | 0.57 h |
| 42 | completed | 74.12% | APG learned topology | learned | 28,810 | 82.95% ± 1.79% | n/a | 0 / 0 / 0 | 0.59 h |

### Seed 2026 (run `1aeec885-bb16-4468-b0cd-2b73c2f77462`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.76% | 78.47% ± 2.68% | 86.00% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 83.59% | 83.03% ± 0.95% | 90.26% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 69,770 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs32 | 69,770 | 84.34% | 83.75% ± 1.57% | 90.15% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs32 | 69,770 | 88.40% | 88.17% ± 0.66% | 89.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.76% | 75.32% | 78.47% | 74.54% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (69770 params) | 83.59% | 81.77% | 83.03% | 81.68% | +4.83 | +4.83 | yes |
| HPO | lr 0.0003, batch 32 | 84.34% | 81.40% | 83.75% | 81.21% | +0.76 | +5.58 | yes |
| APG learned topology | learned (APG) topology | 88.40% | 87.52% | 88.17% | 86.98% | +4.06 | +9.64 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker7), global val 89.40%, test 89.02%, installed.

### Seed 17 (run `cc79cff2-c100-43b1-ac49-def4b4c2ac2e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.91% | 81.04% ± 2.69% | 83.04% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 85.93% | 85.11% ± 1.35% | 88.29% |
| HPO | completed |  | hpo-adam-lr3e-4-bs64 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs64 | 129,770 | 85.00% | 84.32% ± 1.79% | 87.69% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 88.89% | 88.39% ± 0.96% | 91.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.91% | 76.45% | 81.04% | 75.94% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 85.93% | 83.25% | 85.11% | 82.28% | +4.02 | +4.02 | yes |
| HPO | lr 0.0003, batch 64 | 85.00% | 81.75% | 84.32% | 80.66% | -0.92 | +3.10 | no (reverted) |
| APG learned topology | learned (APG) topology | 88.89% | 86.53% | 88.39% | 86.54% | +3.88 | +6.98 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker3), global val 90.77%, test 89.80%, installed.

### Seed 42 (run `bc6debdd-2f99-4675-b674-a751f1c3dec3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 74.59% | 74.12% ± 4.84% | 86.73% |
| NAS | completed |  | seed-baseline | 28,810 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 28,810 | 76.29% | 76.12% ± 3.58% | 88.41% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 28,810 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 28,810 | 75.64% | 75.56% ± 4.89% | 86.74% |
| APG learned topology | completed | learned | seed-baseline | 28,810 | 83.03% | 82.95% ± 1.79% | 87.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.59% | 65.27% | 74.12% | 64.98% | – | – | – |
| NAS | architecture seed-baseline (28810 params) | 76.29% | 70.25% | 76.12% | 70.26% | +1.70 | +1.70 | yes |
| HPO | lr 0.001, batch 32 | 75.64% | 67.72% | 75.56% | 67.65% | -0.65 | +1.05 | no (reverted) |
| APG learned topology | learned (APG) topology | 83.03% | 80.65% | 82.95% | 80.91% | +7.39 | +8.44 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker2), global val 86.77%, test 86.28%, installed.
