# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-11-29 20:21 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.56% ± 0.31 |
| Best model test accuracy | 83.66% ± 0.91 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.66% ± 0.91 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 69.24% | Measurement | mesh | 297,706 | 82.82% ± 0.00% | n/a | 6 / 1 / 0 | 2.89 h |
| 17 | completed | 69.46% | Measurement | mesh | 324,394 | 83.23% ± 0.00% | n/a | 6 / 1 / 0 | 7.70 h |
| 42 | completed | 69.98% | Measurement | mesh | 297,706 | 84.92% ± 0.00% | n/a | 6 / 1 / 0 | 3.94 h |

### Seed 2026 (run `d75e84f4-d5cd-44dd-95a6-db2f1e9c9057`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.59% | 69.24% ± 3.28% | 74.94% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 71.80% | 71.00% ± 3.67% | 78.83% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 71.28% | 70.60% ± 3.69% | 77.22% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 71.13% | 70.16% ± 3.09% | 77.79% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 297,706 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs32 | 297,706 | 71.22% | 70.57% ± 3.74% | 77.20% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 84.06% | 82.82% ± 0.00% | 83.06% |
| APG learned topology | completed | learned | nas-d3-w32x64x128-k3-conv-h64-drop20-c2 | 297,706 | 82.02% | 81.94% ± 1.35% | 85.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.59% | 61.92% | 69.24% | 62.50% | – | – | – |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop20-c2 (297706 params) | 71.80% | 63.84% | 71.00% | 63.96% | +2.20 | +2.20 | yes |
| Aggregation sweep | aggregation trimmed_mean | 71.28% | 62.82% | 70.60% | 62.93% | -0.51 | +1.69 | no (reverted) |
| Synchronization sweep | sync semi_sync | 71.13% | 65.48% | 70.16% | 63.97% | -0.15 | +1.54 | no (reverted) |
| HPO | lr 0.0003, batch 32 | 71.22% | 62.90% | 70.57% | 62.43% | +0.09 | +1.63 | no (reverted) |
| Topology sweep | topology mesh | 84.06% | 84.06% | 82.82% | 82.82% | +12.84 | +14.47 | yes |
| APG learned topology | learned (APG) topology | 82.02% | 80.56% | 81.94% | 80.44% | -2.04 | +12.42 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 0.696 validation accuracy; search for a better architecture on worker data to improve performance before further optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID CIFAR10 data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Workers may be waiting for slow peers; optimize synchronization mode to improve convergence speed and accuracy on non-IID CIFAR-10 data with 8 workers remaining.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy from 0.718 toward target 0.995.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.712 to target 0.995 with 7 experiments and 947 minutes remaining on non-IID cifar10 data.
1. learn_topology chosen by slm: The current mesh topology achieved 0.8406 accuracy, but the target is 0.995. Learning a new topology from measured peer-model losses and waiting times on real workers may improve convergence and final accuracy, especially given the non-IID dirichlet_a05 data where peers
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.06%, test 82.82%, installed.

### Seed 17 (run `40a0f52e-9794-4d2b-bacb-3bd97f22f772`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.60% | 69.46% ± 4.40% | 78.24% |
| NAS | completed |  | seed-baseline | 324,394 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 324,394 | 70.12% | 69.62% ± 4.09% | 78.53% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.74% | 83.23% ± 0.00% | 84.83% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 83.86% | 83.20% ± 0.00% | 84.55% |
| HPO | completed |  | hpo-adam-lr3e-4-bs8 | 324,394 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs8 | 324,394 | 83.68% | 83.48% ± 0.00% | 84.73% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 324,394 | 84.22% | 83.85% ± 0.00% | 85.35% |
| APG learned topology | completed | learned | seed-baseline | 324,394 | 80.46% | 80.35% ± 1.61% | 86.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.60% | 60.68% | 69.46% | 60.94% | – | – | – |
| NAS | architecture seed-baseline (324394 params) | 70.12% | 62.42% | 69.62% | 61.61% | +0.53 | +0.53 | yes |
| Topology sweep | topology mesh | 84.74% | 84.74% | 83.23% | 83.23% | +14.62 | +15.14 | yes |
| Aggregation sweep | aggregation fedavg | 83.86% | 83.86% | 83.20% | 83.20% | -0.88 | +14.26 | no (reverted) |
| HPO | lr 0.0003, batch 8 | 83.68% | 83.68% | 83.48% | 83.48% | -0.18 | +14.08 | no (reverted) |
| Synchronization sweep | sync semi_sync | 84.22% | 84.22% | 83.85% | 83.85% | +0.54 | +14.62 | no (reverted) |
| APG learned topology | learned (APG) topology | 80.46% | 77.68% | 80.35% | 77.60% | -3.76 | +10.86 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 0.696 validation accuracy; search for a better architecture on worker data to improve performance before further optimization.
1. optimize_topology chosen by slm: Improve topology selection on non-IID data to enhance peer learning efficiency before aggregation optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID dirichlet_a05 data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best architecture on worker data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology with 743 minutes remaining and 7 experiments left.
1. learn_topology chosen by slm: Improve mesh topology performance by learning from measured peer-model losses and waiting times on real workers, which is useful for non-IID data like cifar10 with slow peer learning.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 84.74%, test 83.23%, installed.

### Seed 42 (run `725f156e-4d5a-443b-afc2-3e1999306eea`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.64% | 69.98% ± 4.68% | 83.68% |
| NAS | completed |  | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 71.86% | 71.61% ± 4.19% | 82.66% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 85.06% | 84.62% ± 0.00% | 84.05% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w32x64x128-k3-conv-h64-drop0-c2 | 297,706 | 84.82% | 84.94% ± 0.00% | 85.96% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 297,706 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 297,706 | 85.46% | 84.92% ± 0.00% | 84.10% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 297,706 | 84.92% | 84.21% ± 0.00% | 84.78% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs32 | 297,706 | 80.26% | 79.53% ± 2.56% | 86.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.64% | 61.96% | 69.98% | 60.13% | – | – | – |
| NAS | architecture nas-d3-w32x64x128-k3-conv-h64-drop0-c2 (297706 params) | 71.86% | 63.90% | 71.61% | 62.85% | +1.22 | +1.22 | yes |
| Topology sweep | topology mesh | 85.06% | 85.06% | 84.62% | 84.62% | +13.20 | +14.42 | yes |
| Aggregation sweep | aggregation fedavg | 84.82% | 84.82% | 84.94% | 84.94% | -0.24 | +14.18 | yes |
| HPO | lr 0.003, batch 32 | 85.46% | 85.46% | 84.92% | 84.92% | +0.64 | +14.82 | yes |
| Synchronization sweep | sync sync | 84.92% | 84.92% | 84.21% | 84.21% | -0.54 | +14.28 | no (reverted) |
| APG learned topology | learned (APG) topology | 80.26% | 73.64% | 79.53% | 73.79% | -4.66 | +9.62 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small (0.706 accuracy) to reach 0.995 target; search for a better CNN architecture on worker data.
1. optimize_topology chosen by slm: Improve peer-to-peer topology for non-IID data to enhance learning efficiency among peers.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID dirichlet_a05 data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology with 8 workers ready.
1. learn_topology chosen by slm: The current mesh topology is underperforming (0.8546 accuracy) and we have 5 experiments left with ample time. Learning a new peer-to-peer topology from measured losses on the real workers may improve convergence and final validation accuracy, which is critical for reac
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 85.46%, test 84.92%, installed.
