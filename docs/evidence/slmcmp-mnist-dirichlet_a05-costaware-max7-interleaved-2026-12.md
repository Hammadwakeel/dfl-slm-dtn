# Agentic end-to-end supervisor runs: MNIST, 1 seed

Generated 2026-12-09 14:30 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 7 |
| time_budget_minutes | 360 |
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | slm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 91.21% |
| Best model test accuracy | 98.91% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.90% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 91.21% | Measurement | mesh | 129,770 | 98.91% ± 0.00% | n/a | 3 / 1 / 0 | 0.66 h |

### Seed 17 (run `f71283f3-78d8-4c1c-b116-4acb20dd6198`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.05% | 91.21% ± 3.55% | 97.18% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 95.14% | 95.27% ± 2.31% | 98.46% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 98.89% | 99.10% ± 0.00% | 98.96% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 129,770 | 98.95% | 98.91% ± 0.00% | 98.83% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.05% | 87.45% | 91.21% | 87.20% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 95.14% | 92.25% | 95.27% | 92.43% | +4.09 | +4.09 | yes |
| Topology sweep | topology mesh | 98.89% | 98.88% | 99.10% | 99.09% | +3.74 | +7.83 | yes |
| HPO | lr 0.003, batch 64 | 98.95% | 98.95% | 98.91% | 98.90% | +0.07 | +7.90 | yes |

Agent decisions:

1. run_nas chosen by slm: Current baseline model accuracy (0.91) is far from target (0.995); NAS on worker data may find a significantly better architecture before optimizing other hyperparameters.
1. optimize_topology chosen by slm: Measure candidate peer-to-peer topologies to find the one with highest accuracy on global validation split, as peers learn slowly from each other on non-IID data.
1. run_hpo chosen by slm: Tune learning rate and batch size on best architecture (NAS-d3) with mesh topology to improve validation accuracy from 0.988852 toward target 0.995, given high worker readiness and remaining time budget.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker3), global val 98.97%, test 98.90%, installed.
