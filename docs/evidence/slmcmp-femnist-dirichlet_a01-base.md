# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-04 10:11 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 38.28% ± 2.73 |
| Best model test accuracy | 70.72% ± 3.49 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 70.72% ± 3.49 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.82% | Measurement | mesh | 73,150 | 73.16% ± 0.00% | n/a | 6 / 1 / 0 | 2.20 h |
| 17 | completed | 34.48% | Measurement | mesh | 133,150 | 73.22% ± 0.00% | n/a | 6 / 1 / 0 | 2.16 h |
| 42 | completed | 39.53% | Measurement | mesh | 112,830 | 65.79% ± 0.00% | n/a | 6 / 1 / 0 | 2.46 h |

### Seed 2026 (run `60f681e7-64db-46a5-ab46-dce2db4a80be`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 41.15% | 40.82% ± 2.02% | 58.13% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 | 44.27% | 44.09% ± 2.66% | 62.37% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 | 44.65% | 44.39% ± 2.31% | 62.70% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 | 38.50% | 38.24% ± 5.58% | 74.59% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 73,150 | 44.07% | 43.88% ± 2.22% | 61.73% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 | 74.16% | 73.16% ± 0.00% | 72.25% |
| APG learned topology | completed | learned | nas-d3-w16x32x64-k5-conv-h64-drop20 | 73,150 | 57.12% | 57.12% ± 3.75% | 75.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.15% | 39.07% | 40.82% | 38.32% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop20 (73150 params) | 44.27% | 41.32% | 44.09% | 41.09% | +3.12 | +3.12 | yes |
| Aggregation sweep | aggregation fedavg | 44.65% | 41.64% | 44.39% | 41.19% | +0.39 | +3.51 | yes |
| Synchronization sweep | sync async | 38.50% | 27.82% | 38.24% | 27.40% | -6.15 | -2.64 | no (reverted) |
| HPO | lr 0.001, batch 32 | 44.07% | 41.19% | 43.88% | 41.35% | +5.57 | +2.93 | no (reverted) |
| Topology sweep | topology mesh | 74.16% | 74.16% | 73.16% | 73.16% | +30.09 | +33.02 | yes |
| APG learned topology | learned (APG) topology | 57.12% | 53.04% | 57.12% | 52.55% | -17.04 | +15.98 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small with only 0.41 accuracy; need to find a better architecture on worker data before further optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Workers are waiting for slow peers in directed ring topology; optimize sync mode to improve convergence speed toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy before final measurement.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.4465 by optimizing peer-to-peer topology for non-IID femnist data with 8 workers and 7 experiments remaining.
1. learn_topology chosen by slm: The current mesh topology achieved 0.741624 validation accuracy, which is far from the target of 0.995. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve convergence and final accuracy, especially given the non-IID n
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 74.16%, test 73.16%, installed.

Errors recorded during the run:

- measure_step failed: Could not reach worker6 to check training status: <urlopen error timed out>

### Seed 17 (run `3b2fad38-a36a-4020-a56a-d3d1af28b5d9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.62% | 34.48% ± 5.21% | 40.56% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 46.57% | 46.44% ± 4.94% | 65.41% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 45.08% | 44.80% ± 6.23% | 63.78% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 37.72% | 37.61% ± 7.31% | 70.61% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 133,150 | 44.99% | 44.76% ± 3.58% | 62.21% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 73.58% | 73.22% ± 0.00% | 70.44% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 60.30% | 60.40% ± 4.70% | 72.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.62% | 27.07% | 34.48% | 27.07% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 46.57% | 39.31% | 46.44% | 39.07% | +11.95 | +11.95 | yes |
| Aggregation sweep | aggregation trimmed_mean | 45.08% | 35.92% | 44.80% | 35.65% | -1.49 | +10.46 | no (reverted) |
| Synchronization sweep | sync async | 37.72% | 25.42% | 37.61% | 25.49% | -7.36 | +3.10 | no (reverted) |
| HPO | lr 0.001, batch 32 | 44.99% | 39.97% | 44.76% | 40.63% | +7.27 | +10.37 | no (reverted) |
| Topology sweep | topology mesh | 73.58% | 73.58% | 73.22% | 73.22% | +28.59 | +38.96 | yes |
| APG learned topology | learned (APG) topology | 60.30% | 54.41% | 60.40% | 55.12% | -13.28 | +25.68 | – |

Agent decisions:

1. run_nas chosen by slm: Search for a better CNN architecture on worker data to improve validation accuracy from 0.346 towards target 0.995.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy before final measurement.
1. optimize_topology chosen by slm: Improve validation accuracy on femnist dirichlet_a01 with 7 experiments left and 628 minutes remaining by selecting the best peer-to-peer topology from measured losses and waiting times.
1. learn_topology chosen by slm: The current mesh topology achieved 0.735 accuracy, but the target is 0.995. Learning a new topology from measured peer-model losses and waiting times on real workers may improve performance, especially given the non-IID Dirichlet data where peers learn slowly. This step
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 73.58%, test 73.22%, installed.

### Seed 42 (run `488dc01f-7cba-4f7d-993c-1014ee2dfadd`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.54% | 39.53% ± 5.73% | 55.28% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 39.65% | 39.50% ± 6.18% | 55.23% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 39.61% | 39.37% ± 6.63% | 54.23% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 112,830 | 38.16% | 38.03% ± 6.40% | 55.39% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 66.04% | 65.79% ± 0.00% | 61.34% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 65.54% | 66.12% ± 0.00% | 61.13% |
| APG learned topology | completed | learned | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 61.05% | 61.11% ± 1.59% | 61.10% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.54% | 30.59% | 39.53% | 30.98% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 39.65% | 31.76% | 39.50% | 31.52% | +0.11 | +0.11 | yes |
| Aggregation sweep | aggregation fedavg | 39.61% | 29.60% | 39.37% | 29.87% | -0.04 | +0.07 | yes |
| HPO | lr 0.003, batch 64 | 38.16% | 29.60% | 38.03% | 29.19% | -1.45 | -1.38 | no (reverted) |
| Topology sweep | topology mesh | 66.04% | 66.04% | 65.79% | 65.79% | +27.88 | +26.50 | yes |
| Synchronization sweep | sync sync | 65.54% | 65.54% | 66.12% | 66.12% | -0.50 | +26.00 | yes |
| APG learned topology | learned (APG) topology | 61.05% | 59.54% | 61.11% | 59.67% | -4.50 | +21.50 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.395 accuracy) to reach 0.995 target; need better architecture on non-IID Dirichlet data before tuning or topology optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on every worker's own data to improve validation accuracy before final training.
1. optimize_topology chosen by slm: Improve validation accuracy on femnist dirichlet_a01 with 9 experiments remaining and 642 minutes left, targeting 0.995 accuracy. Current directed_ring topology yields only 0.396 accuracy; need to explore better topologies for non-IID data.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy on non-IID femnist data with mesh topology and fedavg aggregation.
1. learn_topology chosen by slm: Current mesh topology yields only 66% accuracy; learning a new topology from measured peer-model losses may improve convergence on this non-IID femnist dataset within remaining budget.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 66.04%, test 65.79%, installed.
