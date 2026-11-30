# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-11-28 20:34 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.84% ± 2.18 |
| Best model test accuracy | 98.63% ± 0.37 |
| Pruned model test accuracy | 98.56% ± 0.59 |
| Model installed on the workers at the end (test) | 98.72% ± 0.31 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.05% | APG learned topology | learned | 22,682 | 98.41% ± 0.27% | 97.98% (11,065) | 7 / 1 / 0 | 1.03 h |
| 17 | completed | 90.87% | Pruning + fine-tune | mesh | 64,240 | 99.15% ± 0.00% | 99.15% (64,240) | 7 / 1 / 0 | 1.21 h |
| 42 | completed | 94.59% | APG learned topology | learned | 32,794 | 98.33% ± 0.35% | n/a | 6 / 1 / 0 | 1.35 h |

### Seed 2026 (run `74bb9b6e-eb6c-4e5d-82ee-208a259758cf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.48% | 96.05% ± 1.45% | 97.50% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 95.64% | 96.34% ± 1.77% | 97.79% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.18% | 96.82% ± 1.07% | 98.26% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.14% | 96.74% ± 0.76% | 97.97% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 22,682 | 96.02% | 96.69% ± 0.84% | 98.11% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 22,682 | 95.35% | 96.00% ± 1.46% | 97.94% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs64 | 22,682 | 97.95% | 98.41% ± 0.27% | 98.49% |
| Pruning + fine-tune | completed | learned | hpo-adam-lr1e-3-bs64-pruned30 | 11,065 | 97.30% | 97.98% ± 0.97% | 98.26% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.48% | 92.05% | 96.05% | 92.89% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 95.64% | 91.38% | 96.34% | 92.18% | +0.17 | +0.17 | yes |
| Aggregation sweep | aggregation fedavg | 96.18% | 94.45% | 96.82% | 95.27% | +0.54 | +0.71 | yes |
| Synchronization sweep | sync semi_sync | 96.14% | 94.63% | 96.74% | 95.58% | -0.05 | +0.66 | yes |
| HPO | lr 0.001, batch 64 | 96.02% | 94.03% | 96.69% | 95.15% | -0.12 | +0.54 | yes |
| Topology sweep | topology directed_ring | 95.35% | 93.30% | 96.00% | 93.95% | -0.67 | -0.12 | no (reverted) |
| APG learned topology | learned (APG) topology | 97.95% | 97.67% | 98.41% | 97.94% | +2.60 | +2.47 | – |
| Pruning + fine-tune | 30% channels pruned (11065 params) | 97.30% | 95.02% | 97.98% | 96.13% | -0.65 | +1.82 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is small (0.9547 accuracy); NAS may find a better architecture to improve validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers in directed ring topology, aiming for 99.5% validation accuracy with 11 experiments remaining.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.9618 to target 0.995 with 7 experiments and 311 minutes remaining on non-IID MNIST data.
1. learn_topology chosen by slm: The current directed ring topology yields ~96% accuracy, but we have 5 experiments left and need to reach 99.5%. Learning a new topology from measured peer-model losses may improve convergence on this non-IID Dirichlet dataset.
1. prune_model chosen by slm: Accuracy is good enough (0.979) and we have 4 experiments left with 300 minutes; pruning will make the model smaller and faster on Jetsons while maintaining performance.
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 97.30% (kept).

Model left on every worker: Pruning + fine-tune (worker4), global val 98.10%, test 98.45%, installed.

### Seed 17 (run `66fba31f-79eb-4447-8ddb-cd06e17c840c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.63% | 90.87% ± 4.41% | 97.58% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 94.42% | 94.73% ± 3.02% | 98.56% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 94.79% | 95.05% ± 2.89% | 98.58% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 94.44% | 94.57% ± 2.74% | 98.44% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 129,770 | 94.98% | 95.12% ± 2.47% | 98.44% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 129,770 | 98.82% | 99.02% ± 0.00% | 98.89% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 129,770 | 98.45% | 98.56% ± 0.29% | 99.05% |
| Pruning + fine-tune | completed | mesh | hpo-adam-lr1e-3-bs32-pruned30 | 64,240 | 99.13% | 99.15% ± 0.00% | 99.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.63% | 84.40% | 90.87% | 85.11% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 94.42% | 89.86% | 94.73% | 90.17% | +3.79 | +3.79 | yes |
| Aggregation sweep | aggregation trimmed_mean | 94.79% | 89.92% | 95.05% | 90.01% | +0.36 | +4.15 | yes |
| Synchronization sweep | sync semi_sync | 94.44% | 89.63% | 94.57% | 90.24% | -0.35 | +3.81 | yes |
| HPO | lr 0.001, batch 32 | 94.98% | 91.30% | 95.12% | 91.30% | +0.55 | +4.35 | yes |
| Topology sweep | topology mesh | 98.82% | 98.82% | 99.02% | 99.02% | +3.83 | +8.18 | yes |
| APG learned topology | learned (APG) topology | 98.45% | 97.80% | 98.56% | 97.93% | -0.37 | +7.82 | – |
| Pruning + fine-tune | 30% channels pruned (64240 params) | 99.13% | 99.13% | 99.15% | 99.15% | +0.68 | +8.50 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small to reach 0.995 accuracy; search for a better architecture on worker data.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy toward 0.995 target.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.9498 to target 0.995 with remaining 7 experiments and 306 minutes on MNIST Dirichlet A05 dataset using directed ring topology.
1. learn_topology chosen by slm: The current mesh topology achieved 0.988 accuracy, but we have 5 experiments left and need to reach 0.995. Learning a new peer-to-peer topology from measured losses on real workers may improve performance for this non-IID Dirichlet dataset.
1. prune_model chosen by slm: Current accuracy 0.988 is close to target 0.995; pruning will reduce model size and improve inference speed on Jetsons while fine-tuning can potentially boost accuracy further within remaining time budget.
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 99.13% (kept).

Model left on every worker: Pruning + fine-tune (worker1), global val 99.13%, test 99.15%, installed.

### Seed 42 (run `ee20e830-ed47-4feb-ae68-aba61e22bf08`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.33% | 94.59% ± 3.09% | 95.51% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.21% | 94.46% ± 3.25% | 94.98% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.21% | 95.61% ± 2.24% | 96.18% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.45% | 95.62% ± 2.28% | 96.96% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 32,794 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 32,794 | 94.45% | 94.70% ± 3.40% | 95.63% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 95.27% | 95.50% ± 2.07% | 96.45% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 98.18% | 98.33% ± 0.35% | 98.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.33% | 89.41% | 94.59% | 88.76% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.21% | 87.86% | 94.46% | 88.13% | -0.12 | -0.12 | yes |
| Topology sweep | topology directed_ring | 95.21% | 91.32% | 95.61% | 91.12% | +1.00 | +0.88 | yes |
| Aggregation sweep | aggregation fedavg | 95.45% | 90.80% | 95.62% | 90.40% | +0.24 | +1.11 | yes |
| HPO | lr 0.001, batch 32 | 94.45% | 87.65% | 94.70% | 88.64% | -1.00 | +0.12 | no (reverted) |
| Synchronization sweep | sync semi_sync | 95.27% | 91.50% | 95.50% | 92.07% | +0.82 | +0.94 | yes |
| APG learned topology | learned (APG) topology | 98.18% | 97.42% | 98.33% | 97.47% | +2.91 | +3.85 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is small and may not achieve target 0.995 accuracy; search for better architecture on worker data.
1. optimize_topology chosen by slm: Improve topology selection on non-IID Dirichlet data to enhance peer learning efficiency before aggregation optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy within remaining budget
1. learn_topology chosen by slm: The current directed_ring topology yields 0.954 validation accuracy, but the target is 0.995. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve performance, especially given the non-IID Dirichlet data where peers lea
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: APG learned topology (worker3), global val 98.45%, test 98.55%, installed.
