# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-11-29 00:33 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.46% ± 2.67 |
| Best model test accuracy | 89.19% ± 1.79 |
| Pruned model test accuracy | 88.97% |
| Model installed on the workers at the end (test) | 88.95% ± 1.76 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.23% | Measurement | mesh | 22,682 | 89.69% ± 0.00% | 88.97% (11,065) | 7 / 1 / 0 | 1.58 h |
| 17 | completed | 81.28% | Measurement | mesh | 129,770 | 91.09% ± 0.00% | n/a | 6 / 1 / 0 | 1.16 h |
| 42 | completed | 74.88% | Measurement | mesh | 28,810 | 86.79% ± 0.00% | n/a | 6 / 1 / 0 | 1.23 h |

### Seed 2026 (run `33c1d0c2-ad84-425e-8102-57d585411ce9`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.35% | 79.23% ± 2.32% | 86.41% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 83.46% | 83.04% ± 1.35% | 89.32% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.92% | 89.69% ± 0.00% | 89.99% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 89.27% | 89.36% ± 0.00% | 89.72% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 22,682 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 22,682 | 89.47% | 89.61% ± 0.00% | 90.19% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 22,682 | 89.50% | 88.98% ± 0.00% | 89.72% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs64 | 22,682 | 88.01% | 87.65% ± 0.67% | 90.25% |
| Pruning + fine-tune | completed | mesh | hpo-adam-lr3e-3-bs64-pruned30 | 11,065 | 88.77% | 88.97% ± 0.00% | 89.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.35% | 76.45% | 79.23% | 76.64% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 83.46% | 81.53% | 83.04% | 81.22% | +4.10 | +4.10 | yes |
| Topology sweep | topology mesh | 89.92% | 89.92% | 89.69% | 89.69% | +6.46 | +10.56 | yes |
| Aggregation sweep | aggregation fedavg | 89.27% | 89.27% | 89.36% | 89.36% | -0.65 | +9.91 | no (reverted) |
| HPO | lr 0.003, batch 64 | 89.47% | 89.47% | 89.61% | 89.61% | +0.20 | +10.11 | yes |
| Synchronization sweep | sync sync | 89.50% | 89.50% | 88.98% | 88.98% | +0.03 | +10.15 | yes |
| APG learned topology | learned (APG) topology | 88.01% | 87.27% | 87.65% | 86.80% | -1.49 | +8.66 | – |
| Pruning + fine-tune | 30% channels pruned (11065 params) | 88.77% | 88.77% | 88.97% | 88.97% | +0.75 | +9.41 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model achieved only 0.79 accuracy, which is far from the 0.995 target. A better architecture search is needed to improve performance before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Improve topology selection for non-IID fashion_mnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's local data to improve validation accuracy before final training rounds.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given remaining budget and current mesh topology.
1. learn_topology chosen by slm: The current mesh topology is underperforming (89.9% accuracy vs 99.5% target). Learning a new topology from measured peer-model losses and waiting times on real workers may find a more efficient communication structure to improve convergence speed and final accuracy, es
1. prune_model chosen by slm: The model has achieved 0.899 accuracy with a mesh topology; pruning will make it faster for Jetson deployment while maintaining good accuracy, and fine-tuning can recover performance.
1. finish_workflow chosen by rule: No further step is available.

Pruning attempts: 30% → 88.77% (kept).

Model left on every worker: Pruning + fine-tune (worker1), global val 88.77%, test 88.97%, installed.

### Seed 17 (run `e790ea91-93bc-4c0d-a51d-3a603bb17fd7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 82.09% | 81.28% ± 2.59% | 84.13% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 86.06% | 85.49% ± 1.53% | 88.98% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.58% | 90.56% ± 0.00% | 91.29% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.75% | 91.09% ± 0.00% | 91.50% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 129,770 | 91.73% | 90.52% ± 0.00% | 91.53% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 129,770 | 91.57% | 90.79% ± 0.00% | 91.13% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs64 | 129,770 | 88.21% | 87.83% ± 1.04% | 90.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 82.09% | 78.43% | 81.28% | 77.72% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 86.06% | 83.30% | 85.49% | 82.94% | +3.96 | +3.96 | yes |
| Topology sweep | topology mesh | 91.58% | 91.58% | 90.56% | 90.56% | +5.53 | +9.49 | yes |
| Aggregation sweep | aggregation metropolis | 91.75% | 91.75% | 91.09% | 91.09% | +0.17 | +9.66 | yes |
| HPO | lr 0.001, batch 64 | 91.73% | 91.73% | 90.52% | 90.52% | -0.02 | +9.64 | yes |
| Synchronization sweep | sync semi_sync | 91.57% | 91.57% | 90.79% | 90.79% | -0.17 | +9.47 | yes |
| APG learned topology | learned (APG) topology | 88.21% | 85.75% | 87.83% | 85.76% | -3.36 | +6.11 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline architecture achieved only 0.82 validation accuracy, which is far from the 0.995 target. A search for a better small CNN on each worker's data is needed to improve model performance before further optimization steps.
1. optimize_topology chosen by slm: Improve peer-to-peer communication efficiency on non-IID fashion_mnist data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size of the best NAS architecture on each worker's local data to improve validation accuracy before final training.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology with metropolis aggregation.
1. learn_topology chosen by slm: The current mesh topology is underperforming (0.9175 accuracy vs 0.995 target). Learning a new topology from measured peer-model losses and waiting times on real workers may find a more efficient communication structure to improve convergence speed and final accuracy wi
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 91.75%, test 91.09%, installed.

### Seed 42 (run `15bd1809-feda-41a0-89d2-01d2cff6ca97`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.15% | 74.88% ± 5.17% | 85.76% |
| NAS | completed |  | seed-baseline | 28,810 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 28,810 | 76.88% | 76.75% ± 3.60% | 86.80% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 85.75% | 86.02% ± 0.00% | 86.08% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 85.92% | 85.24% ± 0.00% | 86.16% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 28,810 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 28,810 | 85.38% | 84.78% ± 0.00% | 85.91% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | seed-baseline | 28,810 | 87.10% | 86.79% ± 0.00% | 87.64% |
| APG learned topology | completed | learned | seed-baseline | 28,810 | 80.50% | 80.30% ± 1.29% | 86.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.15% | 66.27% | 74.88% | 65.32% | – | – | – |
| NAS | architecture seed-baseline (28810 params) | 76.88% | 69.97% | 76.75% | 70.22% | +1.72 | +1.72 | yes |
| Topology sweep | topology mesh | 85.75% | 85.75% | 86.02% | 86.02% | +8.87 | +10.60 | yes |
| Aggregation sweep | aggregation uniform | 85.92% | 85.92% | 85.24% | 85.24% | +0.17 | +10.76 | yes |
| HPO | lr 0.001, batch 32 | 85.38% | 85.38% | 84.78% | 84.78% | -0.53 | +10.23 | no (reverted) |
| Synchronization sweep | sync semi_sync | 87.10% | 87.10% | 86.79% | 86.79% | +1.72 | +11.95 | yes |
| APG learned topology | learned (APG) topology | 80.50% | 79.00% | 80.30% | 78.33% | -6.60 | +5.34 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (75% accuracy) to reach 99.5% target; need better architecture on non-IID data before optimizing other parameters.
1. optimize_topology chosen by slm: Improve topology selection for non-IID data to enhance peer learning efficiency before aggregation optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy before final rounds.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology.
1. learn_topology chosen by slm: The current mesh topology is underperforming (0.871 vs 0.995 target). Learning a new topology from measured peer-model losses and waiting times on real workers may find a more efficient configuration for this non-IID Dirichlet dataset, which could improve validation acc
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 87.10%, test 86.79%, installed.
