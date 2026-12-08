# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-08 09:33 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.47% ± 2.25 |
| Best model test accuracy | 97.37% ± 1.08 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.40% ± 0.26 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.16% | Measurement | chain | 22,682 | 97.19% ± 1.01% | n/a | 3 / 1 / 0 | 0.77 h |
| 17 | completed | 91.30% | Measurement | chain | 129,770 | 96.14% ± 2.85% | n/a | 3 / 1 / 0 | 0.79 h |
| 42 | completed | 95.97% | Measurement | mesh | 32,794 | 98.77% ± 0.00% | n/a | 3 / 1 / 0 | 0.93 h |

### Seed 2026 (run `4e0d9046-7eb4-4340-832f-a81c6b40d127`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.56% | 96.16% ± 1.14% | 97.87% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.97% | 96.63% ± 1.07% | 98.04% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.72% | 97.19% ± 1.01% | 98.27% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.15% | 96.69% ± 1.76% | 98.20% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.56% | 93.27% | 96.16% | 93.99% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.97% | 93.68% | 96.63% | 94.17% | +0.41 | +0.41 | yes |
| Topology sweep | topology chain | 96.72% | 94.10% | 97.19% | 95.01% | +0.75 | +1.17 | yes |
| Aggregation sweep | aggregation uniform | 96.15% | 92.27% | 96.69% | 93.21% | -0.57 | +0.60 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture to improve validation accuracy from 0.955555 toward target 0.995 on non-IID MNIST data.
1. optimize_topology chosen by slm: Current directed_ring topology may not be optimal for non-IID Dirichlet data; need to find best peer-to-peer structure to improve validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize mean worker validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.90%, test 98.21%, installed.

### Seed 17 (run `00908da1-9025-4db6-ba6e-6d2517198796`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.13% | 91.30% ± 4.17% | 96.94% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 94.93% | 95.23% ± 2.77% | 98.46% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.02% | 96.14% ± 2.85% | 98.57% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 95.43% | 95.53% ± 3.09% | 98.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.13% | 85.55% | 91.30% | 86.08% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 94.93% | 90.82% | 95.23% | 90.91% | +3.80 | +3.80 | yes |
| Topology sweep | topology chain | 96.02% | 90.18% | 96.14% | 90.21% | +1.09 | +4.90 | yes |
| Aggregation sweep | aggregation uniform | 95.43% | 90.05% | 95.53% | 89.99% | -0.60 | +4.30 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture on worker data to improve validation accuracy from 0.911256 toward target 0.995.
1. optimize_topology chosen by slm: Improve validation accuracy on non-IID Dirichlet data by finding optimal peer-to-peer topology after NAS found a good architecture.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize mean worker validation accuracy before final training.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker3), global val 98.25%, test 98.22%, installed.

### Seed 42 (run `d968e17a-2734-4697-9c82-24a87bda66e2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.81% | 95.97% ± 1.75% | 96.55% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.31% | 95.62% ± 1.91% | 96.45% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 98.60% | 98.77% ± 0.00% | 98.60% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 98.47% | 98.66% ± 0.00% | 98.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.81% | 92.88% | 95.97% | 92.84% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 95.31% | 92.70% | 95.62% | 92.34% | -0.50 | -0.50 | yes |
| Topology sweep | topology mesh | 98.60% | 98.60% | 98.77% | 98.77% | +3.29 | +2.79 | yes |
| Aggregation sweep | aggregation fedavg | 98.47% | 98.47% | 98.66% | 98.66% | -0.13 | +2.66 | yes |

Agent decisions:

1. run_nas chosen by slm: Search a better small CNN on every worker's own data and validation split to improve baseline accuracy from 0.958 towards target 0.995.
1. optimize_topology chosen by slm: Improve validation accuracy on non-IID Dirichlet data by finding optimal peer-to-peer topology after NAS found a better architecture.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize mean worker validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 98.60%, test 98.77%, installed.
