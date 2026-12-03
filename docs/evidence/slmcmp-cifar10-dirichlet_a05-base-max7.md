# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-03 04:43 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.39% ± 0.79 |
| Best model test accuracy | 84.10% ± 1.06 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 84.10% ± 1.06 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.48% | Measurement | mesh | 297,706 | 83.95% ± 0.00% | n/a | 3 / 1 / 0 | 2.07 h |
| 17 | completed | 69.29% | Measurement | mesh | 324,394 | 82.89% ± 0.00% | n/a | 3 / 1 / 0 | 4.54 h |
| 42 | completed | 70.40% | Measurement | mesh | 297,706 | 85.47% ± 0.00% | n/a | 3 / 1 / 0 | 2.77 h |

### Seed 2026 (run `958d8f91-80bb-4c1a-a0c4-f1879ab1c899`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.17% | 68.48% ± 3.50% | 76.39% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 71.43% | 70.47% ± 3.60% | 78.57% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 84.12% | 83.89% ± 0.00% | 83.41% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 84.64% | 83.95% ± 0.00% | 83.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.17% | 60.56% | 68.48% | 60.28% | – | – | – |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop20-c2 (297706 params) | 71.43% | 64.90% | 70.47% | 64.31% | +2.26 | +2.26 | yes |
| Topology sweep | topology mesh | 84.12% | 84.12% | 83.89% | 83.89% | +12.69 | +14.95 | yes |
| Aggregation sweep | aggregation trimmed_mean | 84.64% | 84.64% | 83.95% | 83.95% | +0.52 | +15.47 | yes |

Agent decisions:

1. run_nas chosen by slm: Current baseline model is too small with only 0.6917 validation accuracy; need to search for a better architecture on worker data to improve performance before further optimization.
1. optimize_topology chosen by slm: NAS found a model but no topology has been selected; need to find an optimal peer-to-peer topology for non-IID data before training further.
1. optimize_aggregation chosen by slm: Workers' models disagree on non-IID data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.64%, test 83.95%, installed.

### Seed 17 (run `4545b4ff-1a0c-44b9-b795-65cd39057f35`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.31% | 69.29% ± 6.08% | 77.64% |
| NAS | completed |  | seed-baseline | 324,394 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 324,394 | 67.29% | 67.32% ± 7.38% | 76.33% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 83.60% | 82.89% ± 0.00% | 84.81% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 83.44% | 83.56% ± 0.00% | 84.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.31% | 59.24% | 69.29% | 59.19% | – | – | – |
| NAS | architecture seed-baseline (324394 params) | 67.29% | 55.24% | 67.32% | 55.28% | -2.02 | -2.02 | no (reverted) |
| Topology sweep | topology mesh | 83.60% | 83.60% | 82.89% | 82.89% | +16.31 | +14.28 | yes |
| Aggregation sweep | aggregation fedavg | 83.44% | 83.44% | 83.56% | 83.56% | -0.16 | +14.12 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (69.3% accuracy) and needs improvement before further optimization steps. NAS will find a better architecture on worker data.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID dirichlet_a05 data; need to find optimal topology before aggregation tuning.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID dirichlet_a05 data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.60%, test 82.89%, installed.

### Seed 42 (run `df7098c6-5fe1-466c-83ac-4fb730bb4166`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.84% | 70.40% ± 3.11% | 81.79% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 71.94% | 71.48% ± 3.98% | 83.47% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 86.20% | 85.47% ± 0.00% | 85.15% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.40% | 84.56% ± 0.00% | 84.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.84% | 65.44% | 70.40% | 63.32% | – | – | – |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop0-c2 (297706 params) | 71.94% | 65.00% | 71.48% | 63.65% | +1.10 | +1.10 | yes |
| Topology sweep | topology mesh | 86.20% | 86.20% | 85.47% | 85.47% | +14.26 | +15.36 | yes |
| Aggregation sweep | aggregation fedavg | 85.40% | 85.40% | 84.56% | 84.56% | -0.80 | +14.56 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 70.8% validation accuracy; search for a better architecture on worker data to improve performance before tuning hyperparameters.
1. optimize_topology chosen by slm: Improve topology selection for non-IID data to boost validation accuracy toward 0.995 target
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID dirichlet_a05 data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 86.20%, test 85.47%, installed.
