# Agentic end-to-end supervisor runs: FEMNIST, 1 seed

Generated 2026-12-09 16:03 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 70.01% |
| Best model test accuracy | 82.96% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.95% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 70.01% | Measurement | mesh | 133,150 | 82.96% ± 0.02% | n/a | 3 / 1 / 0 | 0.87 h |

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
