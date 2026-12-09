# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-09 19:18 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 79.22% ± 1.73 |
| Best model test accuracy | 89.65% ± 0.99 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 89.65% ± 0.98 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.45% | Measurement | mesh | 28,554 | 89.52% ± 0.02% | n/a | 3 / 1 / 0 | 0.84 h |
| 17 | completed | 80.43% | Measurement | mesh | 129,770 | 90.92% ± 0.01% | n/a | 3 / 1 / 0 | 0.65 h |
| 42 | completed | 76.78% | Measurement | mesh | 109,450 | 88.50% ± 0.03% | n/a | 3 / 1 / 0 | 0.74 h |

### Seed 2026 (run `c87bd70b-89ae-4f26-a2c9-80a730fe4797`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.66% | 80.45% ± 1.81% | 87.32% |
| NAS | completed |  | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 82.91% | 82.52% ± 2.11% | 89.44% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 89.62% | 89.41% ± 0.01% | 89.45% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k3-conv-h64-drop0 | 28,554 | 90.06% | 89.52% ± 0.02% | 89.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.66% | 77.03% | 80.45% | 77.27% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k3-conv-h64-drop0 (28554 params) | 82.91% | 80.25% | 82.52% | 79.60% | +2.25 | +2.25 | yes |
| Topology sweep | topology mesh | 89.62% | 89.60% | 89.41% | 89.39% | +6.71 | +8.96 | yes |
| Synchronization sweep | sync semi_sync | 90.06% | 90.00% | 89.52% | 89.50% | +0.44 | +9.40 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model achieved 0.806 accuracy; NAS may find a better architecture to reach 0.995 target with minimal cost given only 471 minutes remaining and 8 workers ready.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID data; need to find best topology for directed_ring-1796842042-3198cc with NAS architecture
1. optimize_sync chosen by slm: Select sync mode to improve accuracy on mesh topology with slow peers
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 90.08%, test 89.51%, installed.

### Seed 17 (run `37b91e65-d132-4c0a-b070-f0cec6b8e033`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.15% | 80.43% ± 2.27% | 83.09% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 85.74% | 85.02% ± 1.80% | 88.25% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 91.63% | 90.92% ± 0.01% | 91.60% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 129,770 | 91.49% | 91.12% ± 0.01% | 91.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.15% | 77.82% | 80.43% | 77.18% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 85.74% | 82.22% | 85.02% | 81.58% | +4.59 | +4.59 | yes |
| Topology sweep | topology mesh | 91.63% | 91.62% | 90.92% | 90.89% | +5.89 | +10.48 | yes |
| HPO | lr 0.001, batch 64 | 91.49% | 91.47% | 91.12% | 91.10% | -0.15 | +10.34 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model (0.8115) is far from target (0.995); NAS can find a better architecture on worker data before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Measure candidate peer-to-peer topologies to find the one with highest accuracy on global validation split, as peers learn slowly from each other on non-IID data.
1. run_hpo chosen by slm: Tune learning rate and batch size on best NAS architecture to improve validation accuracy from 0.9163 towards target 0.995, with estimated cost of 72.7 MB and 9.2 minutes.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker3), global val 91.65%, test 90.91%, installed.

### Seed 42 (run `7cdd3ee5-6089-482e-9481-6738070a390c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.99% | 76.78% ± 4.97% | 86.34% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 80.15% | 79.99% ± 2.46% | 88.40% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w64x64-k5-conv-h64-drop35 | 109,450 | 88.63% | 88.67% ± 0.02% | 89.07% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 109,450 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs32 | 109,450 | 88.79% | 88.50% ± 0.03% | 89.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.99% | 67.03% | 76.78% | 66.65% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (109450 params) | 80.15% | 76.10% | 79.99% | 76.43% | +3.16 | +3.16 | yes |
| Topology sweep | topology mesh | 88.63% | 88.60% | 88.67% | 88.63% | +8.48 | +11.65 | yes |
| HPO | lr 0.001, batch 32 | 88.79% | 88.77% | 88.50% | 88.44% | +0.15 | +11.80 | yes |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small (0.77 accuracy) and needs a better architecture to reach the 0.995 target; NAS will search for an optimal CNN on each worker's data with moderate cost (12 MB, 16 min).
1. optimize_topology chosen by slm: Current directed_ring topology may not be optimal for non-IID data; need to find best topology structure to maximize validation accuracy before fine-tuning hyperparameters.
1. run_hpo chosen by slm: Tune learning rate and batch size on best architecture (NAS-d2) after topology optimization to improve validation accuracy from 0.886 towards target 0.995.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker3), global val 88.82%, test 88.53%, installed.
