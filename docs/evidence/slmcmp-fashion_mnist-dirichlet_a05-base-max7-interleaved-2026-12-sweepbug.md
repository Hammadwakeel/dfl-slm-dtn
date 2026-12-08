# Agentic end-to-end supervisor runs: FASHION_MNIST, 1 seed

Generated 2026-12-08 00:44 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 80.58% |
| Best model test accuracy | 91.02% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.02% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 80.58% | Measurement | mesh | 129,770 | 91.02% ± 0.00% | n/a | 3 / 1 / 0 | 0.83 h |

### Seed 17 (run `d111209d-d634-416a-b47a-006b317600d9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.18% | 80.58% ± 2.13% | 83.64% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 85.99% | 85.44% ± 1.02% | 88.06% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 91.92% | 91.02% ± 0.00% | 91.69% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 91.63% | 90.84% ± 0.00% | 91.71% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.18% | 77.82% | 80.58% | 77.16% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 85.99% | 84.68% | 85.44% | 84.08% | +4.81 | +4.81 | yes |
| Topology sweep | topology mesh | 91.92% | 91.92% | 91.02% | 91.02% | +5.93 | +10.74 | yes |
| Aggregation sweep | aggregation uniform | 91.63% | 91.63% | 90.84% | 90.84% | -0.28 | +10.46 | yes |

Agent decisions:

1. run_nas chosen by slm: Search a better small CNN on every worker's own data and validation split to improve baseline accuracy from 0.812 towards 0.995 target.
1. optimize_topology chosen by slm: Improve topology selection to boost validation accuracy toward 0.995 target on non-IID fashion_mnist data after NAS completion.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.92%, test 91.02%, installed.
