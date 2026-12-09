# Agentic end-to-end supervisor runs: FASHION_MNIST, 1 seed

Generated 2026-12-09 15:10 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 80.43% |
| Best model test accuracy | 90.92% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.91% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 80.43% | Measurement | mesh | 129,770 | 90.92% ± 0.01% | n/a | 3 / 1 / 0 | 0.65 h |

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
