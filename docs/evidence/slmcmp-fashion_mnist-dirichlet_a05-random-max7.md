# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-06 20:36 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | random |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.12% ± 1.59 |
| Best model test accuracy | 84.51% ± 2.67 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 86.61% ± 1.33 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.39% | Measurement | mesh | 28,810 | 88.29% ± 0.00% | n/a | 0 / 1 / 0 | 0.88 h |
| 17 | completed | 79.09% | APG learned topology | learned | 28,810 | 82.59% ± 1.99% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 75.87% | APG learned topology | learned | 28,810 | 82.66% ± 1.66% | n/a | 0 / 0 / 0 | 0.56 h |

### Seed 2026 (run `f9bed35d-b866-4d53-8466-914dd36cbe6f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.67% | 79.39% ± 1.86% | 86.34% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 28,810 | 80.26% | 80.36% ± 2.03% | 86.95% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 28,810 | 79.31% | 79.26% ± 3.83% | 85.44% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 28,810 | 89.00% | 88.29% ± 0.00% | 88.92% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.67% | 76.22% | 79.39% | 76.40% | – | – | – |
| Aggregation sweep | aggregation trimmed_mean | 80.26% | 76.53% | 80.36% | 77.49% | +0.58 | +0.58 | yes |
| Synchronization sweep | sync sync | 79.31% | 70.68% | 79.26% | 70.71% | -0.94 | -0.36 | no (reverted) |
| Topology sweep | topology mesh | 89.00% | 89.00% | 88.29% | 88.29% | +9.69 | +9.33 | yes |

Agent decisions:

1. optimize_aggregation chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. optimize_sync chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. optimize_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 89.00%, test 88.29%, installed.

### Seed 17 (run `83aa75b8-9f5e-42b3-bece-59e9f0f57fbb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.82% | 79.09% ± 1.97% | 81.34% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 28,810 | 80.01% | 79.00% ± 3.06% | 84.49% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | baseline | 28,810 | 77.89% | 77.09% ± 5.52% | 84.11% |
| APG learned topology | completed | learned | baseline | 28,810 | 83.42% | 82.59% ± 1.99% | 87.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.82% | 77.63% | 79.09% | 76.90% | – | – | – |
| Synchronization sweep | sync async | 80.01% | 76.93% | 79.00% | 75.49% | +0.19 | +0.19 | yes |
| Aggregation sweep | aggregation uniform | 77.89% | 67.15% | 77.09% | 66.69% | -2.12 | -1.92 | no (reverted) |
| APG learned topology | learned (APG) topology | 83.42% | 81.25% | 82.59% | 80.06% | +5.53 | +3.60 | – |

Agent decisions:

1. optimize_sync chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. optimize_aggregation chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by policy_random: No search step remains.

Model left on every worker: APG learned topology (worker7), global val 87.48%, test 86.51%, installed.

### Seed 42 (run `c780b72b-cd13-4346-b292-6f6662b28dc6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.78% | 75.87% ± 6.84% | 86.57% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 28,810 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs32 | 28,810 | 77.88% | 77.59% ± 6.12% | 88.34% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs32 | 28,810 | 83.25% | 82.66% ± 1.66% | 89.22% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | learned | hpo-adam-lr3e-4-bs32 | 28,810 | 83.14% | 82.22% ± 2.00% | 89.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.78% | 61.58% | 75.87% | 60.86% | – | – | – |
| HPO | lr 0.0003, batch 32 | 77.88% | 65.10% | 77.59% | 65.30% | +2.10 | +2.10 | yes |
| APG learned topology | learned (APG) topology | 83.25% | 79.43% | 82.66% | 79.37% | +5.37 | +7.47 | – |
| Aggregation sweep | aggregation uniform | 83.14% | 78.38% | 82.22% | 77.25% | -0.12 | +7.36 | yes |

Agent decisions:

1. run_hpo chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. optimize_aggregation chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by policy_random: No search step remains.

Model left on every worker: APG learned topology (worker5), global val 85.93%, test 85.03%, installed.
