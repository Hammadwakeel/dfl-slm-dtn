# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-09 17:41 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 94.06% ± 2.09 |
| Best model test accuracy | 98.89% ± 0.15 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.89% ± 0.15 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.16% | Measurement | mesh | 22,682 | 99.06% ± 0.00% | n/a | 3 / 1 / 0 | 0.65 h |
| 17 | completed | 91.21% | Measurement | mesh | 129,770 | 98.91% ± 0.00% | n/a | 3 / 1 / 0 | 0.66 h |
| 42 | completed | 94.81% | Measurement | mesh | 32,794 | 98.70% ± 0.00% | n/a | 3 / 1 / 0 | 0.94 h |

### Seed 2026 (run `43b9fc1c-23cc-43fd-bc8b-6fd106948ba0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.63% | 96.16% ± 1.29% | 97.75% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.07% | 96.60% ± 1.22% | 98.17% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 98.33% | 98.72% ± 0.00% | 98.42% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 22,682 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 22,682 | 98.39% | 99.06% ± 0.00% | 98.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.63% | 93.27% | 96.16% | 94.03% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 96.07% | 93.23% | 96.60% | 94.21% | +0.44 | +0.44 | yes |
| Topology sweep | topology mesh | 98.33% | 98.33% | 98.72% | 98.72% | +2.27 | +2.70 | yes |
| HPO | lr 0.003, batch 32 | 98.39% | 98.38% | 99.06% | 99.05% | +0.05 | +2.75 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model accuracy (0.956) is significantly below target (0.995). NAS is needed to find a better architecture before optimizing other hyperparameters, as starting with a larger/better model will yield higher gains from subsequent steps.
1. optimize_topology chosen by slm: Peers are learning slowly on non-IID data; need to find the topology with highest accuracy on global validation split.
1. run_hpo chosen by slm: Tune learning rate and batch size on local data to improve accuracy from 0.9833, which is below the 0.995 target. This is a high-impact step with good expected gain per cost (6.4 MB, 7.1 min).
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker4), global val 98.40%, test 99.06%, installed.

### Seed 17 (run `f71283f3-78d8-4c1c-b116-4acb20dd6198`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.05% | 91.21% ± 3.55% | 97.18% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 95.14% | 95.27% ± 2.31% | 98.46% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 98.89% | 99.10% ± 0.00% | 98.96% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 129,770 | 98.95% | 98.91% ± 0.00% | 98.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.05% | 87.45% | 91.21% | 87.20% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 95.14% | 92.25% | 95.27% | 92.43% | +4.09 | +4.09 | yes |
| Topology sweep | topology mesh | 98.89% | 98.88% | 99.10% | 99.09% | +3.74 | +7.83 | yes |
| HPO | lr 0.003, batch 64 | 98.95% | 98.95% | 98.91% | 98.90% | +0.07 | +7.90 | yes |

Agent decisions:

1. run_nas chosen by slm: Current baseline model accuracy (0.91) is far from target (0.995); NAS on worker data may find a significantly better architecture before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Measure candidate peer-to-peer topologies to find the one with highest accuracy on global validation split, as peers learn slowly from each other on non-IID data.
1. run_hpo chosen by slm: Tune learning rate and batch size on best architecture (NAS-d3) with mesh topology to improve validation accuracy from 0.988852 toward target 0.995, given high worker readiness and remaining time budget.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker3), global val 98.97%, test 98.90%, installed.

### Seed 42 (run `e6ecec47-990b-489b-90c5-e76b2eed9494`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.57% | 94.81% ± 3.20% | 95.99% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.19% | 94.54% ± 2.64% | 95.68% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 98.47% | 98.70% ± 0.00% | 98.62% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 32,794 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 32,794 | 98.43% | 98.60% ± 0.01% | 98.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.57% | 87.35% | 94.81% | 87.53% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.19% | 89.40% | 94.54% | 90.29% | -0.38 | -0.38 | yes |
| Topology sweep | topology mesh | 98.47% | 98.43% | 98.70% | 98.69% | +4.28 | +3.90 | yes |
| HPO | lr 0.001, batch 64 | 98.43% | 98.43% | 98.60% | 98.59% | -0.03 | +3.87 | yes |

Agent decisions:

1. run_nas chosen by slm: Current baseline model (0.9457) is far from target (0.995); NAS can find a better architecture on worker data with high expected gain; cost is acceptable relative to remaining time and communication budget.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID Dirichlet data; need to find optimal topology for highest accuracy.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve accuracy from 0.9847 towards 0.995 target, using the proven mesh topology.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 98.48%, test 98.70%, installed.
