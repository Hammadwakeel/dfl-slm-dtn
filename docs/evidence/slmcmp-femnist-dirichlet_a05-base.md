# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-11-29 05:47 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.71% ± 1.51 |
| Best model test accuracy | 82.68% ± 1.39 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.68% ± 1.39 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 67.35% | Measurement | mesh | 73,150 | 80.74% ± 0.00% | n/a | 6 / 1 / 0 | 1.69 h |
| 17 | completed | 70.81% | Measurement | mesh | 133,150 | 83.90% ± 0.00% | n/a | 6 / 1 / 0 | 1.68 h |
| 42 | completed | 67.97% | Measurement | mesh | 112,830 | 83.40% ± 0.00% | n/a | 6 / 1 / 0 | 1.84 h |

### Seed 2026 (run `29a6f095-e5cb-43cd-9995-96cedbc345e8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.84% | 67.35% ± 2.41% | 76.59% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 72.73% | 72.30% ± 1.01% | 79.70% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 73.11% | 72.53% ± 0.92% | 79.24% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 72.76% | 72.36% ± 1.28% | 79.29% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 73,150 | 73.08% | 72.84% ± 1.38% | 80.40% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 73,150 | 81.61% | 80.74% ± 0.00% | 80.66% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs64 | 73,150 | 76.79% | 75.97% ± 3.22% | 81.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.84% | 63.99% | 67.35% | 63.28% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (73150 params) | 72.73% | 70.86% | 72.30% | 70.39% | +4.90 | +4.90 | yes |
| Aggregation sweep | aggregation metropolis | 73.11% | 71.81% | 72.53% | 70.91% | +0.37 | +5.27 | yes |
| Synchronization sweep | sync sync | 72.76% | 70.93% | 72.36% | 70.41% | -0.35 | +4.92 | yes |
| HPO | lr 0.001, batch 64 | 73.08% | 71.15% | 72.84% | 70.53% | +0.32 | +5.24 | yes |
| Topology sweep | topology mesh | 81.61% | 81.61% | 80.74% | 80.74% | +8.54 | +13.78 | yes |
| APG learned topology | learned (APG) topology | 76.79% | 71.10% | 75.97% | 69.89% | -4.82 | +8.96 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.678 accuracy) to reach 0.995 target; need better architecture on non-IID Dirichlet data before optimizing other parameters.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy on non-IID femnist data with 11 experiments remaining and 670 minutes budget.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy from 0.731 towards target 0.995.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.731 to target 0.995 with 7 experiments and 645 minutes remaining on femnist dirichlet_a05 dataset.
1. learn_topology chosen by slm: The current mesh topology achieved 0.816 accuracy, but we have 5 experiments left and need to reach 0.995. Learning a new peer-to-peer topology from measured losses could improve convergence on this non-IID femnist dataset with the remaining budget.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 81.61%, test 80.74%, installed.

### Seed 17 (run `bf698ada-3541-4470-85ec-0bed47066cdb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.98% | 70.81% ± 3.31% | 77.41% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 76.08% | 76.16% ± 1.51% | 81.22% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 77.04% | 76.70% ± 1.12% | 81.05% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 76.73% | 76.69% ± 1.29% | 81.33% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs32 | 133,150 | 75.70% | 75.52% ± 1.60% | 80.18% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 83.46% | 83.90% ± 0.00% | 83.16% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop35 | 133,150 | 81.07% | 80.89% ± 0.76% | 84.17% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.98% | 66.21% | 70.81% | 66.07% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (133150 params) | 76.08% | 72.45% | 76.16% | 73.41% | +5.09 | +5.09 | yes |
| Aggregation sweep | aggregation uniform | 77.04% | 75.71% | 76.70% | 74.94% | +0.97 | +6.06 | yes |
| Synchronization sweep | sync sync | 76.73% | 74.11% | 76.69% | 74.61% | -0.32 | +5.74 | yes |
| HPO | lr 0.003, batch 32 | 75.70% | 72.48% | 75.52% | 72.91% | -1.03 | +4.72 | no (reverted) |
| Topology sweep | topology mesh | 83.46% | 83.46% | 83.90% | 83.90% | +7.76 | +12.48 | yes |
| APG learned topology | learned (APG) topology | 81.07% | 79.53% | 80.89% | 79.54% | -2.39 | +10.09 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.71 accuracy) to reach 0.995 target; need better architecture on non-IID femnist data with 8 workers.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's own data to improve validation accuracy before final measurement.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.77 to target 0.995 with 7 experiments and 649 minutes remaining on femnist dirichlet_a05 dataset.
1. learn_topology chosen by slm: The current mesh topology achieved 0.8346 validation accuracy, but the target is 0.995. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve convergence and final accuracy, especially given the non-IID Dirichlet split a
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.46%, test 83.90%, installed.

Errors recorded during the run:

- measure_step failed: Could not reach worker8 to check training status: <urlopen error timed out>

### Seed 42 (run `0b30b062-fe65-47ca-a9df-d0ad33809dd7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.37% | 67.97% ± 4.11% | 77.89% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 73.74% | 73.52% ± 3.69% | 81.17% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 73.05% | 73.09% ± 4.16% | 81.96% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 73.77% | 73.57% ± 3.94% | 81.63% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 112,830 | 72.13% | 71.81% ± 4.18% | 80.87% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 83.26% | 83.40% ± 0.00% | 83.12% |
| APG learned topology | completed | learned | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 80.98% | 81.36% ± 0.45% | 81.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.37% | 59.99% | 67.97% | 59.34% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 73.74% | 65.94% | 73.52% | 65.77% | +5.37 | +5.37 | yes |
| Aggregation sweep | aggregation metropolis | 73.05% | 64.36% | 73.09% | 64.74% | -0.69 | +4.68 | no (reverted) |
| Synchronization sweep | sync sync | 73.77% | 65.16% | 73.57% | 65.23% | +0.72 | +5.41 | yes |
| HPO | lr 0.003, batch 64 | 72.13% | 62.68% | 71.81% | 62.71% | -1.65 | +3.76 | no (reverted) |
| Topology sweep | topology mesh | 83.26% | 83.26% | 83.40% | 83.40% | +11.14 | +14.89 | yes |
| APG learned topology | learned (APG) topology | 80.98% | 80.03% | 81.36% | 80.34% | -2.28 | +12.61 | – |

Agent decisions:

1. run_nas chosen by slm: Current baseline model (0.684 accuracy) is far from target (0.995). NAS will search for a better architecture on worker data to improve performance before further optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID femnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Workers may be waiting for slow peers; optimize synchronization mode to improve convergence on non-IID femnist data with 11 experiments remaining.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.7377 to target 0.995 with 7 experiments and 643 minutes remaining on femnist dirichlet_a05 dataset.
1. learn_topology chosen by slm: The current mesh topology achieved 0.8326 validation accuracy, but the target is 0.995 with only 5 experiments left. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve convergence and final accuracy, especially given 
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.26%, test 83.40%, installed.
