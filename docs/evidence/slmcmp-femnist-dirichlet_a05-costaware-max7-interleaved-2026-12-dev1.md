# Agentic end-to-end supervisor runs: FEMNIST, 1 seed

Generated 2026-12-09 12:15 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.51% |
| Best model test accuracy | 83.48% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.48% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 69.51% | Measurement | mesh | 133,150 | 83.48% ± 0.00% | n/a | 3 / 1 / 0 | 1.03 h |

### Seed 17 (run `46aa7d0c-4969-4b69-814c-a69684baeeae`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.59% | 69.51% ± 2.10% | 76.18% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 75.63% | 75.91% ± 1.40% | 80.54% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 82.95% | 82.92% ± 0.00% | 82.37% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 82.96% | 83.48% ± 0.00% | 83.35% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.59% | 66.93% | 69.51% | 66.71% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 75.63% | 71.68% | 75.91% | 73.30% | +6.04 | +6.04 | yes |
| Topology sweep | topology mesh | 82.95% | 82.95% | 82.92% | 82.92% | +7.31 | +13.35 | yes |
| Aggregation sweep | aggregation trimmed_mean | 82.96% | 82.96% | 83.48% | 83.48% | +0.02 | +13.37 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model accuracy (0.696) is far from target (0.995). NAS can find a better architecture on worker data with high expected gain; cost (64.8 MB, 18.2 min) is reasonable given remaining resources and time.
1. optimize_topology chosen by slm: Peers learn slowly on non-IID data; need to find optimal topology for highest accuracy.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) to maximize validation accuracy with current mesh topology.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 82.96%, test 83.48%, installed.
