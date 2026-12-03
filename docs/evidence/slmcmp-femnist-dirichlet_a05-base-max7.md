# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-02 10:09 UTC by `scripts/paper_campaign.py`.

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

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.57% ± 0.59 |
| Best model test accuracy | 82.64% ± 0.98 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.64% ± 0.98 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.80% | Measurement | mesh | 73,150 | 81.26% ± 0.00% | n/a | 3 / 1 / 0 | 1.35 h |
| 17 | completed | 70.25% | Measurement | mesh | 133,150 | 83.23% ± 0.00% | n/a | 3 / 1 / 0 | 1.12 h |
| 42 | completed | 69.67% | Measurement | mesh | 112,830 | 83.44% ± 0.00% | n/a | 3 / 1 / 0 | 1.33 h |

### Seed 2026 (run `5ae4305e-f6c4-4dae-898c-47f6328bd716`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.23% | 68.80% ± 1.07% | 77.05% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 72.56% | 72.16% ± 0.48% | 79.63% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 82.58% | 81.26% ± 0.00% | 81.23% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 81.43% | 80.78% ± 0.00% | 80.87% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.23% | 67.98% | 68.80% | 66.92% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (73150 params) | 72.56% | 71.58% | 72.16% | 71.57% | +3.34 | +3.34 | yes |
| Topology sweep | topology mesh | 82.58% | 82.58% | 81.26% | 81.26% | +10.02 | +13.35 | yes |
| Aggregation sweep | aggregation fedavg | 81.43% | 81.43% | 80.78% | 80.78% | -1.15 | +12.20 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 0.692 validation accuracy; NAS will search for a better architecture on each worker's data to improve performance before further optimization steps.
1. optimize_topology chosen by slm: Improve topology selection for non-IID femnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 82.58%, test 81.26%, installed.

### Seed 17 (run `74a0418f-5b67-450c-ac0f-5b22500a068a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.52% | 70.25% ± 2.69% | 77.30% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 75.91% | 75.84% ± 1.62% | 80.61% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.08% | 83.10% ± 0.00% | 83.00% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.45% | 83.23% ± 0.00% | 83.03% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.52% | 66.21% | 70.25% | 65.62% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 75.91% | 72.08% | 75.84% | 72.28% | +5.39 | +5.39 | yes |
| Topology sweep | topology mesh | 83.08% | 83.08% | 83.10% | 83.10% | +7.17 | +12.56 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.45% | 83.45% | 83.23% | 83.23% | +0.37 | +12.93 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (70.5% accuracy) to reach 99.5% target; need better architecture on non-IID data before optimizing other parameters.
1. optimize_topology chosen by slm: Improve topology selection for non-IID femnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.45%, test 83.23%, installed.

### Seed 42 (run `d9237302-93cb-418f-9340-14ed3fb3277b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.80% | 69.67% ± 4.10% | 78.77% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 72.47% | 72.17% ± 4.41% | 81.40% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.40% | 83.44% ± 0.00% | 83.46% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.23% | 83.42% ± 0.00% | 82.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.80% | 59.06% | 69.67% | 59.79% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 72.47% | 62.73% | 72.17% | 62.30% | +2.67 | +2.67 | yes |
| Topology sweep | topology mesh | 83.40% | 83.40% | 83.44% | 83.44% | +10.93 | +13.60 | yes |
| Aggregation sweep | aggregation trimmed_mean | 83.23% | 83.23% | 83.42% | 83.42% | -0.17 | +13.43 | yes |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture on worker data to improve validation accuracy from 0.698 towards target 0.995, as current baseline is underperforming and NAS can find optimized models.
1. optimize_topology chosen by slm: Improve topology selection for non-IID femnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward to improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.40%, test 83.44%, installed.
