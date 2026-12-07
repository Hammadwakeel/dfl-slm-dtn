# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-07 08:17 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | random |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 67.97% ± 1.07 |
| Best model test accuracy | 78.76% ± 2.96 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 80.14% ± 1.85 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.90% | APG learned topology | learned | 35,518 | 74.57% ± 2.01% | n/a | 0 / 0 / 0 | 0.63 h |
| 17 | completed | 69.31% | Measurement | mesh | 35,518 | 80.92% ± 0.00% | n/a | 0 / 1 / 0 | 0.85 h |
| 42 | completed | 66.70% | Measurement | learned | 112,830 | 80.77% ± 0.86% | n/a | 0 / 0 / 0 | 0.89 h |

### Seed 2026 (run `c6799636-79bf-4e85-bfea-c054ef8f8010`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.30% | 67.90% ± 2.60% | 76.48% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 35,518 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 35,518 | 68.38% | 67.83% ± 1.26% | 76.34% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 35,518 | 66.76% | 66.64% ± 2.61% | 76.67% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs64 | 35,518 | 74.93% | 74.57% ± 2.01% | 79.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.30% | 64.18% | 67.90% | 62.98% | – | – | – |
| HPO | lr 0.003, batch 64 | 68.38% | 66.94% | 67.83% | 66.30% | +0.08 | +0.08 | yes |
| Synchronization sweep | sync async | 66.76% | 61.53% | 66.64% | 61.48% | -1.62 | -1.54 | no (reverted) |
| APG learned topology | learned (APG) topology | 74.93% | 72.41% | 74.57% | 71.90% | +8.17 | +6.63 | – |

Agent decisions:

1. run_hpo chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. optimize_sync chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by policy_random: No search step remains.

Model left on every worker: APG learned topology (worker2), global val 77.78%, test 77.60%, installed.

### Seed 17 (run `2c81c041-feb7-4a8c-a374-385a44a8668c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.64% | 69.31% ± 3.25% | 74.95% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 35,518 | 70.58% | 70.39% ± 2.42% | 76.15% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 35,518 | 80.63% | 80.92% ± 0.00% | 80.02% |
| APG learned topology | completed | learned | baseline | 35,518 | 75.55% | 75.53% ± 2.98% | 78.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.64% | 62.01% | 69.31% | 61.87% | – | – | – |
| Aggregation sweep | aggregation metropolis | 70.58% | 64.76% | 70.39% | 64.55% | +0.94 | +0.94 | yes |
| Topology sweep | topology mesh | 80.63% | 80.63% | 80.92% | 80.92% | +10.05 | +10.99 | yes |
| APG learned topology | learned (APG) topology | 75.55% | 68.98% | 75.53% | 68.88% | -5.08 | +5.91 | – |

Agent decisions:

1. optimize_aggregation chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. optimize_topology chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 80.63%, test 80.92%, installed.

### Seed 42 (run `21044a94-17ef-4f55-a0fc-260eaec1b606`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.20% | 66.70% ± 4.53% | 75.40% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 35,518 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs32 | 35,518 | 70.25% | 69.83% ± 3.25% | 79.71% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs32 | 35,518 | 77.52% | 77.25% ± 1.83% | 78.80% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | learned | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 80.36% | 80.77% ± 0.86% | 81.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.20% | 59.43% | 66.70% | 59.22% | – | – | – |
| HPO | lr 0.003, batch 32 | 70.25% | 62.68% | 69.83% | 62.64% | +3.04 | +3.04 | yes |
| APG learned topology | learned (APG) topology | 77.52% | 74.73% | 77.25% | 74.32% | +7.27 | +10.32 | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 80.36% | 78.58% | 80.77% | 79.28% | +2.84 | +13.16 | yes |

Agent decisions:

1. run_hpo chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. run_nas chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by policy_random: No search step remains.

Model left on every worker: Measurement (worker8), global val 81.50%, test 81.92%, installed.
