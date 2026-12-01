# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-01 20:51 UTC by `scripts/paper_campaign.py`.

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

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.15% ± 2.27 |
| Best model test accuracy | 96.20% ± 0.65 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.02% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.17% | Measurement | directed_ring | 22,682 | 96.78% ± 1.11% | n/a | 3 / 1 / 0 | 0.66 h |
| 17 | completed | 90.99% | Measurement | chain | 129,770 | 96.51% ± 2.00% | n/a | 3 / 1 / 0 | 0.78 h |
| 42 | completed | 95.29% | Baseline | directed_ring | 32,794 | 95.29% ± 1.97% | n/a | 3 / 1 / 0 | 0.93 h |

### Seed 2026 (run `386f997e-2f1d-47f0-960e-94b036c7c02c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.57% | 96.17% ± 1.66% | 97.91% |
| NAS | completed |  | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.01% | 96.62% ± 1.09% | 97.96% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.02% | 96.74% ± 1.02% | 98.22% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x16x32-k5-conv-h64-drop20 | 22,682 | 96.07% | 96.78% ± 1.11% | 97.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.57% | 92.07% | 96.17% | 92.89% | – | – | – |
| NAS | architecture nas-d3-w16x16x32-k5-conv-h64-drop20 (22682 params) | 96.01% | 94.30% | 96.62% | 95.08% | +0.44 | +0.44 | yes |
| Aggregation sweep | aggregation fedavg | 96.02% | 94.15% | 96.74% | 95.10% | +0.01 | +0.44 | yes |
| Synchronization sweep | sync sync | 96.07% | 93.33% | 96.78% | 94.19% | +0.06 | +0.50 | yes |

Agent decisions:

1. run_nas chosen by slm: Current baseline model (0.9557) is below target (0.995); search for a better CNN architecture on worker data to improve performance.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; test aggregation rules to improve validation accuracy before proceeding with topology or sync optimization.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker2), global val 97.45%, test 98.10%, installed.

### Seed 17 (run `17004287-1310-474c-959e-598fbf99ed4f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.83% | 90.99% ± 3.52% | 97.55% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 94.84% | 95.04% ± 2.49% | 98.56% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.29% | 96.40% ± 2.55% | 98.82% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 96.47% | 96.51% ± 2.00% | 98.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.83% | 86.33% | 90.99% | 86.39% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 94.84% | 91.35% | 95.04% | 91.36% | +4.02 | +4.02 | yes |
| Topology sweep | topology chain | 96.29% | 91.28% | 96.40% | 91.44% | +1.45 | +5.47 | yes |
| Aggregation sweep | aggregation fedavg | 96.47% | 92.02% | 96.51% | 92.20% | +0.18 | +5.65 | yes |

Agent decisions:

1. run_nas chosen by slm: Baseline model is small and underperforming (90.8%); NAS can find a better architecture to improve validation accuracy toward 99.5% target.
1. optimize_topology chosen by slm: Improve topology selection for non-IID Dirichlet data to boost validation accuracy toward 0.995 target.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to select best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) by quality-gated reward.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker4), global val 98.23%, test 98.11%, installed.

### Seed 42 (run `eaaf93cd-96b6-4762-95ef-b2e897569c9b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.07% | 95.29% ± 1.97% | 96.41% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.78% | 94.93% ± 2.25% | 95.97% |
| Topology sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 94.97% | 95.14% ± 3.02% | 95.87% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | seed-baseline | 32,794 | 93.25% | 93.59% ± 4.64% | 94.15% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.07% | 91.78% | 95.29% | 91.44% | – | – | – |
| NAS | architecture seed-baseline (32794 params) | 94.78% | 90.52% | 94.93% | 90.31% | -0.29 | -0.29 | yes |
| Topology sweep | topology directed_ring | 94.97% | 89.85% | 95.14% | 89.39% | +0.19 | -0.10 | yes |
| Aggregation sweep | aggregation fedavg | 93.25% | 83.21% | 93.59% | 83.69% | -1.72 | -1.82 | no (reverted) |

Agent decisions:

1. run_nas chosen by slm: Baseline model achieved 0.9507 accuracy; need to reach 0.995 with 6 experiments left. Search for a better CNN architecture on worker data to improve performance.
1. optimize_topology chosen by slm: Improve topology selection for non-IID Dirichlet data to enhance peer learning efficiency before final training rounds.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID Dirichlet data; need to find best aggregation rule before final training.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Baseline (worker7), global val 97.50%, test 97.86%, installed.
