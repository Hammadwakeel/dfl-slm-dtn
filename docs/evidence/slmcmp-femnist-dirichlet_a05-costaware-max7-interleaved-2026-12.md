# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 21:27 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.66% ± 0.97 |
| Best model test accuracy | 81.85% ± 1.12 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.85% ± 1.09 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.20% | Measurement | mesh | 73,150 | 82.25% ± 0.02% | n/a | 3 / 1 / 0 | 0.90 h |
| 17 | completed | 70.01% | Measurement | mesh | 133,150 | 82.96% ± 0.02% | n/a | 3 / 1 / 0 | 0.87 h |
| 42 | completed | 67.78% | Measurement | mesh | 33,438 | 80.32% ± 0.02% | n/a | 3 / 1 / 0 | 1.24 h |

### Seed 2026 (run `c0dd5ae2-cf7f-4e28-ba2e-38c15ec60295`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.52% | 68.20% ± 2.05% | 76.66% |
| NAS | completed |  | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 72.64% | 72.14% ± 0.73% | 79.54% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x32x64-k5-conv-h64-drop0 | 73,150 | 82.25% | 81.16% ± 0.02% | 80.82% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 73,150 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 73,150 | 83.33% | 82.25% ± 0.02% | 82.18% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.52% | 64.56% | 68.20% | 63.48% | – | – | – |
| NAS | architecture nas-d3-w16x32x64-k5-conv-h64-drop0 (73150 params) | 72.64% | 71.36% | 72.14% | 70.98% | +4.11 | +4.11 | yes |
| Topology sweep | topology mesh | 82.25% | 82.18% | 81.16% | 81.14% | +9.61 | +13.72 | yes |
| HPO | lr 0.003, batch 64 | 83.33% | 83.31% | 82.25% | 82.21% | +1.08 | +14.80 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.685 accuracy); NAS can find a better architecture on worker data before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Select best topology for non-IID data to improve accuracy
1. run_hpo chosen by slm: Tune learning rate and batch size on mesh topology to improve validation accuracy from 0.82247 towards target 0.995, with high expected gain given NAS already found a good architecture.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 83.35%, test 82.24%, installed.

### Seed 17 (run `abdfeb18-0aa1-49db-8d3b-8f1fdb76335b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.05% | 70.01% ± 3.24% | 76.28% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 75.96% | 75.94% ± 1.68% | 80.43% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 83.14% | 83.08% ± 0.03% | 82.73% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 133,150 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 133,150 | 83.17% | 82.96% ± 0.02% | 82.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.05% | 64.73% | 70.01% | 64.56% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 75.96% | 72.28% | 75.94% | 72.47% | +5.91 | +5.91 | yes |
| Topology sweep | topology mesh | 83.14% | 83.10% | 83.08% | 83.05% | +7.18 | +13.10 | yes |
| HPO | lr 0.003, batch 32 | 83.17% | 83.13% | 82.96% | 82.93% | +0.03 | +13.12 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.70 accuracy) and NAS has large expected gain per cost with 16.2 MB/17.8 min cost estimate
1. optimize_topology chosen by slm: Select best topology for non-IID data to improve accuracy
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve accuracy from 0.83143 towards target 0.995, after NAS and topology optimization are complete.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 83.20%, test 82.95%, installed.

### Seed 42 (run `4e48814f-6002-4b6b-989f-911f944f91bf`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 67.94% | 67.78% ± 4.38% | 77.66% |
| NAS | completed |  | nas-d2-w32x64-k3-conv-h0-drop0-attn | 33,438 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w32x64-k3-conv-h0-drop0-attn | 33,438 | 67.57% | 67.36% ± 4.66% | 77.39% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d2-w32x64-k3-conv-h0-drop0-attn | 33,438 | 79.27% | 79.55% ± 0.02% | 79.27% |
| HPO | completed |  | hpo-adam-lr3e-3-bs32 | 33,438 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs32 | 33,438 | 80.21% | 80.32% ± 0.02% | 80.10% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 67.94% | 60.84% | 67.78% | 60.07% | – | – | – |
| NAS | architecture nas-d2-w32x64-k3-conv-h0-drop0-attn (33438 params) | 67.57% | 57.73% | 67.36% | 57.39% | -0.38 | -0.38 | yes |
| Topology sweep | topology mesh | 79.27% | 79.23% | 79.55% | 79.51% | +11.70 | +11.33 | yes |
| HPO | lr 0.003, batch 32 | 80.21% | 80.18% | 80.32% | 80.30% | +0.94 | +12.27 | yes |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small (accuracy 0.679) to reach the target of 0.995; NAS will search for a better architecture on worker data with estimated cost of 16.2 MB and 17.6 minutes.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID data; need to find optimal topology for highest accuracy.
1. run_hpo chosen by slm: Tune learning rate and batch size on best NAS architecture (mesh topology) to improve validation accuracy from 0.793 toward target 0.995.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker6), global val 80.25%, test 80.36%, installed.
