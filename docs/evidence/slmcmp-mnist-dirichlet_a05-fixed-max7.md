# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-06 11:08 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | mnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | fixed |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.81% ± 2.29 |
| Best model test accuracy | 98.40% ± 0.09 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.65% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.76% | APG learned topology | learned | 28,554 | 98.30% ± 0.17% | n/a | 0 / 0 / 0 | 0.55 h |
| 17 | completed | 90.60% | APG learned topology | learned | 129,770 | 98.52% ± 0.40% | n/a | 0 / 0 / 0 | 0.56 h |
| 42 | completed | 95.07% | APG learned topology | learned | 32,794 | 98.37% ± 0.28% | n/a | 0 / 1 / 0 | 0.74 h |

### Seed 2026 (run `41c6bfc0-9b70-4ba8-866e-b9e84483471f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.12% | 95.76% ± 1.12% | 97.33% |
| NAS | completed |  | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 95.63% | 95.97% ± 1.33% | 97.79% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 28,554 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs32 | 28,554 | 94.55% | 95.00% ± 1.48% | 97.10% |
| APG learned topology | completed | learned | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 97.94% | 98.30% ± 0.17% | 98.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.12% | 92.38% | 95.76% | 93.06% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k3-conv-h64-drop0 (28554 params) | 95.63% | 93.45% | 95.97% | 93.75% | +0.51 | +0.51 | yes |
| HPO | lr 0.003, batch 32 | 94.55% | 92.07% | 95.00% | 92.24% | -1.09 | -0.57 | no (reverted) |
| APG learned topology | learned (APG) topology | 97.94% | 97.57% | 98.30% | 98.02% | +3.39 | +2.82 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker2), global val 98.17%, test 98.49%, installed.

### Seed 17 (run `b173bc81-ff48-4837-9f93-345f012d297a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.49% | 90.60% ± 4.21% | 96.90% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 93.60% | 94.08% ± 3.12% | 98.20% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 129,770 | 95.07% | 95.19% ± 2.50% | 98.41% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 129,770 | 98.41% | 98.52% ± 0.40% | 98.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.49% | 83.61% | 90.60% | 83.55% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 93.60% | 87.68% | 94.08% | 89.02% | +3.10 | +3.10 | yes |
| HPO | lr 0.001, batch 32 | 95.07% | 91.48% | 95.19% | 91.26% | +1.47 | +4.58 | yes |
| APG learned topology | learned (APG) topology | 98.41% | 97.48% | 98.52% | 97.58% | +3.34 | +7.92 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker3), global val 98.72%, test 98.77%, installed.

### Seed 42 (run `fcd89d07-ba50-4f58-9c96-dd4f0f3d5ee4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.87% | 95.07% ± 3.01% | 95.31% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.63% | 94.98% ± 2.66% | 96.31% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 32,794 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 32,794 | 94.13% | 94.34% ± 4.97% | 94.96% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 98.19% | 98.37% ± 0.28% | 98.24% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.87% | 88.26% | 95.07% | 88.02% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.63% | 88.73% | 94.98% | 89.94% | -0.23 | -0.23 | yes |
| HPO | lr 0.001, batch 32 | 94.13% | 81.63% | 94.34% | 82.19% | -0.50 | -0.73 | no (reverted) |
| APG learned topology | learned (APG) topology | 98.19% | 97.73% | 98.37% | 97.83% | +4.06 | +3.33 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: APG learned topology (worker6), global val 98.43%, test 98.69%, installed.
