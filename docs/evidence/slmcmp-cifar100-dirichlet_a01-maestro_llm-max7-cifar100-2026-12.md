# Agentic end-to-end supervisor runs: CIFAR100, 3 seeds

Generated 2026-12-16 05:53 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar100 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 19.34% ± 0.42 |
| Best model test accuracy | 19.71% ± 0.47 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 22.49% ± 0.50 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 19.93% | Baseline | directed_ring | 347,524 | 19.93% ± 1.18% | n/a | 0 / 0 / 0 | 2.92 h |
| 17 | completed | 19.06% | Baseline | directed_ring | 347,524 | 19.06% ± 1.62% | n/a | 0 / 0 / 0 | 2.72 h |
| 42 | completed | 19.03% | ablation_training | star | 347,524 | 20.15% ± 1.89% | n/a | 0 / 0 / 0 | 3.34 h |

### Seed 2026 (run `99bd4fac-3116-4dbc-9d6b-417a474b8a85`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 20.16% | 19.93% ± 1.18% | 29.12% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 14.80% | 14.95% ± 1.29% | 35.26% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 15.34% | 15.62% ± 1.38% | 37.99% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 15.16% | 15.14% ± 1.44% | 37.38% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 20.16% | 18.18% | 19.93% | 18.06% | – | – | – |
| ablation_training | ablation_training | 14.80% | 12.44% | 14.95% | 12.86% | -5.36 | -5.36 | – |
| ablation_training | ablation_training | 15.34% | 12.46% | 15.62% | 12.90% | +0.54 | -4.82 | – |
| ablation_training | ablation_training | 15.16% | 13.06% | 15.14% | 12.95% | -0.18 | -5.01 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: Baseline (worker7), global val 22.42%, test 22.14%, installed.

### Seed 17 (run `bb86a046-fc6b-47f8-ac92-2f627782afca`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.31% | 19.06% ± 1.62% | 24.76% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 19.14% | 18.90% ± 1.50% | 28.37% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 18.81% | 18.47% ± 1.70% | 27.73% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 18.92% | 18.51% ± 1.77% | 27.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.31% | 16.40% | 19.06% | 16.77% | – | – | – |
| ablation_training | ablation_training | 19.14% | 17.64% | 18.90% | 17.22% | -0.18 | -0.18 | – |
| ablation_training | ablation_training | 18.81% | 17.14% | 18.47% | 16.50% | -0.33 | -0.50 | – |
| ablation_training | ablation_training | 18.92% | 16.40% | 18.51% | 16.49% | +0.11 | -0.39 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: Baseline (worker5), global val 22.20%, test 22.13%, installed.

### Seed 42 (run `dd3c4515-e1ee-4071-998f-1def216d8986`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 18.95% | 19.03% ± 2.29% | 31.94% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 19.99% | 20.15% ± 1.89% | 37.09% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 19.86% | 20.10% ± 2.02% | 36.25% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 347,524 | 19.87% | 19.96% ± 2.14% | 36.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 18.95% | 16.42% | 19.03% | 16.70% | – | – | – |
| ablation_training | ablation_training | 19.99% | 16.36% | 20.15% | 17.17% | +1.04 | +1.04 | – |
| ablation_training | ablation_training | 19.86% | 15.98% | 20.10% | 16.28% | -0.14 | +0.91 | – |
| ablation_training | ablation_training | 19.87% | 16.26% | 19.96% | 16.69% | +0.01 | +0.92 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker6), global val 22.76%, test 23.19%, installed.
