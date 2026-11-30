# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-11-30 09:44 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 52.89% ± 5.92 |
| Best model test accuracy | 94.07% ± 2.42 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 94.07% ± 2.42 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 58.88% | Measurement | mesh | 69,770 | 97.36% ± 0.00% | n/a | 6 / 1 / 0 | 0.98 h |
| 17 | completed | 44.83% | Measurement | mesh | 129,770 | 91.61% ± 0.00% | n/a | 6 / 1 / 0 | 1.14 h |
| 42 | completed | 54.96% | Measurement | mesh | 32,794 | 93.25% ± 0.00% | n/a | 6 / 1 / 0 | 1.81 h |

### Seed 2026 (run `99dc297f-0a14-4945-bb8e-ae65217c196e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.36% | 58.88% ± 7.28% | 68.78% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 63.22% | 63.64% ± 10.20% | 79.54% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 96.42% | 96.95% ± 0.00% | 97.01% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 96.77% | 97.12% ± 0.00% | 97.34% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 69,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 69,770 | 96.17% | 96.71% ± 0.00% | 96.82% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 97.15% | 97.36% ± 0.00% | 97.55% |
| APG learned topology | completed | learned | nas-d3-w16x32x64-k5-conv-h64-drop0 | 69,770 | 82.44% | 83.19% ± 6.73% | 98.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.36% | 47.87% | 58.88% | 48.81% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (69770 params) | 63.22% | 49.89% | 63.64% | 49.83% | +4.87 | +4.87 | yes |
| Topology sweep | topology mesh | 96.42% | 96.42% | 96.95% | 96.95% | +33.19 | +38.06 | yes |
| Aggregation sweep | aggregation fedavg | 96.77% | 96.77% | 97.12% | 97.12% | +0.35 | +38.41 | yes |
| HPO | lr 0.001, batch 32 | 96.17% | 96.17% | 96.71% | 96.71% | -0.60 | +37.81 | no (reverted) |
| Synchronization sweep | sync sync | 97.15% | 97.15% | 97.36% | 97.36% | +0.98 | +38.79 | yes |
| APG learned topology | learned (APG) topology | 82.44% | 71.51% | 83.19% | 72.31% | -14.71 | +24.08 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (58.3% accuracy) and needs improvement before further optimization steps.
1. optimize_topology chosen by slm: Current directed_ring topology yields 0.632 accuracy on non-IID MNIST data; need to explore better topologies before aggregation tuning.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's local data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology with fedavg aggregation.
1. learn_topology chosen by slm: The current mesh topology achieved 0.971 accuracy, but the target is 0.995. Learning a new topology from measured peer-model losses and waiting times on real workers may improve performance, especially given the non-IID Dirichlet data where peers learn slowly. This step
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 97.15%, test 97.36%, installed.

### Seed 17 (run `8f0394ba-d623-420b-9563-3d0f9509ae23`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 44.62% | 44.83% ± 6.17% | 63.51% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 52.89% | 52.77% ± 6.93% | 76.13% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 86.65% | 86.20% ± 0.00% | 86.12% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 90.06% | 89.50% ± 0.00% | 91.25% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 129,770 | 84.58% | 84.45% ± 0.00% | 86.52% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 92.20% | 91.61% ± 0.00% | 92.36% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 66.95% | 67.17% ± 8.85% | 96.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 44.62% | 37.77% | 44.83% | 37.71% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 52.89% | 39.01% | 52.77% | 38.73% | +8.27 | +8.27 | yes |
| Topology sweep | topology mesh | 86.65% | 86.65% | 86.20% | 86.20% | +33.76 | +42.03 | yes |
| Aggregation sweep | aggregation trimmed_mean | 90.06% | 90.06% | 89.50% | 89.50% | +3.42 | +45.45 | yes |
| HPO | lr 0.001, batch 64 | 84.58% | 84.58% | 84.45% | 84.45% | -5.48 | +39.97 | no (reverted) |
| Synchronization sweep | sync semi_sync | 92.20% | 92.20% | 91.61% | 91.61% | +7.62 | +47.58 | yes |
| APG learned topology | learned (APG) topology | 66.95% | 49.47% | 67.17% | 49.09% | -25.25 | +22.33 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 0.446 validation accuracy; search for a better CNN architecture on each worker's data to improve performance before further optimization.
1. optimize_topology chosen by slm: Improve peer-to-peer communication efficiency on non-IID MNIST data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy within remaining budget
1. learn_topology chosen by slm: The current mesh topology achieved only 0.921987 validation accuracy, which is far from the target of 0.995. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve communication efficiency and model performance, especiall
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 92.20%, test 91.61%, installed.

### Seed 42 (run `6d368d4f-ce75-4130-89fc-5b08f40f5ce3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.02% | 54.96% ± 6.42% | 77.97% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 55.93% | 55.89% ± 6.31% | 79.67% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 93.27% | 93.25% ± 0.00% | 92.59% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 84.90% | 84.88% ± 0.00% | 89.64% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 32,794 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 32,794 | 85.31% | 84.15% ± 0.00% | 82.62% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 32,794 | 91.55% | 91.99% ± 0.00% | 90.87% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 57.64% | 57.70% ± 4.64% | 78.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.02% | 40.19% | 54.96% | 40.31% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 55.93% | 40.32% | 55.89% | 40.13% | +0.91 | +0.91 | yes |
| Topology sweep | topology mesh | 93.27% | 93.27% | 93.25% | 93.25% | +37.33 | +38.24 | yes |
| Aggregation sweep | aggregation uniform | 84.90% | 84.90% | 84.88% | 84.88% | -8.37 | +29.87 | no (reverted) |
| HPO | lr 0.0003, batch 32 | 85.31% | 85.31% | 84.15% | 84.15% | +0.42 | +30.29 | no (reverted) |
| Synchronization sweep | sync sync | 91.55% | 91.55% | 91.99% | 91.99% | +6.23 | +36.52 | no (reverted) |
| APG learned topology | learned (APG) topology | 57.64% | 49.36% | 57.70% | 49.87% | -33.91 | +2.62 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.55 accuracy) to reach 0.995 target; need better architecture on non-IID data before tuning or topology optimization.
1. optimize_topology chosen by slm: Improve topology selection to enhance learning on non-IID Dirichlet data with 13 experiments remaining and 325 minutes budget.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy within remaining budget
1. learn_topology chosen by slm: The current mesh topology is underperforming (0.915 accuracy vs 0.995 target). Learning a new peer-to-peer topology from measured losses and waiting times on real workers may find a more efficient configuration for this non-IID Dirichlet dataset, potentially improving c
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 93.27%, test 93.25%, installed.
