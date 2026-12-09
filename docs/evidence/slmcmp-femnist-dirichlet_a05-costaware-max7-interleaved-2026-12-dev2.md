# Agentic end-to-end supervisor runs: FEMNIST, 1 seed

Generated 2026-12-09 13:15 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.31% |
| Best model test accuracy | 82.96% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.96% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 69.31% | Measurement | mesh | 133,150 | 82.96% ± 0.00% | n/a | 3 / 1 / 0 | 0.94 h |

### Seed 17 (run `d33a63b3-6f78-402a-a7c7-fc8b9a553455`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.30% | 69.31% ± 2.14% | 75.83% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 76.04% | 75.70% ± 1.74% | 80.13% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 133,150 | 74.75% | 74.80% ± 2.09% | 80.59% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 83.16% | 82.96% ± 0.00% | 82.45% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.30% | 65.09% | 69.31% | 65.16% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 76.04% | 72.15% | 75.70% | 71.96% | +6.74 | +6.74 | yes |
| HPO | lr 0.003, batch 64 | 74.75% | 70.40% | 74.80% | 70.91% | -1.29 | +5.45 | no (reverted) |
| Topology sweep | topology mesh | 83.16% | 83.16% | 82.96% | 82.96% | +8.41 | +13.86 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small (0.69 accuracy) and needs a better architecture to reach 0.995 target; NAS has highest expected accuracy gain per MB among remaining steps.
1. run_hpo chosen by slm: Tune learning rate and batch size on best NAS architecture to improve accuracy before optimizing other hyperparameters; low cost (63.9 MB) relative to remaining budget.
1. optimize_topology chosen by slm: Current directed_ring topology yields 76% accuracy; need to reach 99.5%. Topology optimization may improve convergence on non-IID femnist data with high communication cost but potentially large accuracy gain.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.16%, test 82.96%, installed.
