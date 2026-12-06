# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-05 20:03 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 40.22% ± 8.63 |
| Best model test accuracy | 64.76% ± 6.68 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 64.76% ± 6.68 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 38.49% | Measurement | mesh | 324,394 | 68.52% ± 0.00% | n/a | 6 / 1 / 0 | 7.06 h |
| 17 | completed | 51.54% | Measurement | mesh | 324,394 | 70.38% ± 0.00% | n/a | 6 / 1 / 0 | 8.19 h |
| 42 | completed | 30.61% | Measurement | mesh | 95,434 | 55.38% ± 0.00% | n/a | 6 / 1 / 0 | 2.93 h |

### Seed 2026 (run `02eecdfb-562e-4239-a8dc-2114b99fa693`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 38.25% | 38.49% ± 7.29% | 51.94% |
| NAS | completed |  | nas-d3-w32x32x128-k3-conv-h64-drop35 | 56,810 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x32x128-k3-conv-h64-drop35 | 56,810 | 35.73% | 35.57% ± 6.37% | 51.34% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 66.22% | 65.37% ± 0.00% | 62.92% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 67.86% | 68.13% ± 0.00% | 67.31% |
| HPO | completed |  | hpo-adam-lr3e-4-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs8 | 324,394 | 68.82% | 68.52% ± 0.00% | 68.25% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs8 | 324,394 | 67.30% | 67.37% ± 0.00% | 68.16% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs8 | 324,394 | 51.32% | 51.50% ± 5.17% | 79.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 38.25% | 24.58% | 38.49% | 24.65% | – | – | – |
| NAS | architecture nas-d3-w32x32x128-k3-conv-h64-drop35 (56810 params) | 35.73% | 23.08% | 35.57% | 23.09% | -2.52 | -2.52 | no (reverted) |
| Topology sweep | topology mesh | 66.22% | 66.22% | 65.37% | 65.37% | +30.50 | +27.97 | yes |
| Aggregation sweep | aggregation trimmed_mean | 67.86% | 67.86% | 68.13% | 68.13% | +1.64 | +29.61 | yes |
| HPO | lr 0.0003, batch 8 | 68.82% | 68.82% | 68.52% | 68.52% | +0.96 | +30.57 | yes |
| Synchronization sweep | sync semi_sync | 67.30% | 67.30% | 67.37% | 67.37% | -1.52 | +29.05 | no (reverted) |
| APG learned topology | learned (APG) topology | 51.32% | 45.44% | 51.50% | 45.57% | -15.98 | +13.07 | – |

Agent decisions:

1. run_nas chosen by slm: Current baseline model is too small with only 0.3825 validation accuracy; need to search for a better CNN architecture on worker data before further optimization.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID dirichlet_a01 data; NAS found architecture but topology needs optimization to improve validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID CIFAR-10 data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size on workers' own data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given remaining budget and current mesh topology with trimmed mean aggregation.
1. learn_topology chosen by slm: Current validation accuracy (0.6882) is far from target (0.995). Learning a new topology from measured peer-model losses and waiting times on real workers may improve convergence speed and final accuracy, especially given the non-IID dirichlet_a01 data where peers learn
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 68.82%, test 68.52%, installed.

### Seed 17 (run `cd3a87ed-f2f1-469f-9c05-5435c5a5c4be`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 51.58% | 51.54% ± 10.48% | 58.80% |
| NAS | completed |  | nas-d3-w32x32x64-k3-conv-h0-drop0 | 29,802 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x32x64-k3-conv-h0-drop0 | 29,802 | 41.93% | 41.75% ± 11.81% | 48.94% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 69.60% | 68.94% ± 0.00% | 67.67% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 324,394 | 69.86% | 68.54% ± 0.00% | 68.22% |
| HPO | completed |  | hpo-adam-lr1e-3-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs8 | 324,394 | 71.76% | 70.38% ± 0.00% | 68.95% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs8 | 324,394 | 69.40% | 69.24% ± 0.00% | 67.89% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs8 | 324,394 | 51.77% | 51.56% ± 5.96% | 71.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.58% | 37.10% | 51.54% | 37.24% | – | – | – |
| NAS | architecture nas-d3-w32x32x64-k3-conv-h0-drop0 (29802 params) | 41.93% | 27.92% | 41.75% | 28.02% | -9.65 | -9.65 | no (reverted) |
| Topology sweep | topology mesh | 69.60% | 69.60% | 68.94% | 68.94% | +27.67 | +18.02 | yes |
| Aggregation sweep | aggregation fedavg | 69.86% | 69.86% | 68.54% | 68.54% | +0.26 | +18.28 | yes |
| HPO | lr 0.001, batch 8 | 71.76% | 71.76% | 70.38% | 70.38% | +1.90 | +20.18 | yes |
| Synchronization sweep | sync sync | 69.40% | 69.40% | 69.24% | 69.24% | -2.36 | +17.82 | no (reverted) |
| APG learned topology | learned (APG) topology | 51.77% | 42.56% | 51.56% | 42.63% | -17.63 | +0.19 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small with only 0.5158 validation accuracy; need to search for a better architecture on worker data before further optimization.
1. optimize_topology chosen by slm: NAS found a new architecture, need to find an optimal topology for it on non-IID data before training
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID data; need to find best aggregation rule for mesh topology.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy from 0.6986 toward target 0.995.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given remaining budget and current mesh topology with fedavg aggregation.
1. learn_topology chosen by slm: Current mesh topology yields only 0.7176 accuracy, far from 0.995 target. Learning a new topology from measured peer-model losses and waiting times on real workers may improve convergence for this non-IID dirichlet_a01 dataset.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 71.76%, test 70.38%, installed.

### Seed 42 (run `38a86bbe-d7a2-4b48-bb95-35e60ab2fcf2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 30.46% | 30.61% ± 8.13% | 36.37% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 35.40% | 35.45% ± 6.74% | 56.09% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 53.42% | 53.79% ± 0.00% | 51.38% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 53.48% | 53.51% ± 0.00% | 51.19% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 95,434 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 95,434 | 52.10% | 51.89% ± 0.00% | 49.02% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 55.44% | 55.38% ± 0.00% | 52.56% |
| APG learned topology | completed | learned | nas-d3-w32x64x128-k3-conv-h0-drop35 | 95,434 | 36.05% | 36.07% ± 4.53% | 47.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 30.46% | 13.26% | 30.61% | 13.99% | – | – | – |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h0-drop35 (95434 params) | 35.40% | 26.12% | 35.45% | 26.13% | +4.94 | +4.94 | yes |
| Topology sweep | topology mesh | 53.42% | 53.42% | 53.79% | 53.79% | +18.02 | +22.96 | yes |
| Aggregation sweep | aggregation fedavg | 53.48% | 53.48% | 53.51% | 53.51% | +0.06 | +23.02 | yes |
| HPO | lr 0.001, batch 32 | 52.10% | 52.10% | 51.89% | 51.89% | -1.38 | +21.64 | no (reverted) |
| Synchronization sweep | sync sync | 55.44% | 55.44% | 55.38% | 55.38% | +3.34 | +24.98 | yes |
| APG learned topology | learned (APG) topology | 36.05% | 29.48% | 36.07% | 29.57% | -19.39 | +5.59 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small with only 0.30 accuracy; need to search for a better architecture on worker data before optimizing other parameters.
1. optimize_topology chosen by slm: Improve peer-to-peer topology selection for non-IID data to enhance learning efficiency among peers.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID dirichlet_a01 data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given non-IID data and slow peers in mesh topology.
1. learn_topology chosen by slm: The current mesh topology yields only 0.5544 validation accuracy, far from the 0.995 target. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve communication efficiency and model performance, especially given the non-
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 55.44%, test 55.38%, installed.
