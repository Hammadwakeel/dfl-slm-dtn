# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-26 08:10 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 38.18% ± 2.62 |
| Best model test accuracy | 51.38% ± 13.91 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 54.87% ± 11.00 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.73% | ablation_training | mesh | 35,518 | 68.85% ± 0.00% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 34.58% | ablation_training | chain | 35,518 | 34.81% ± 5.24% | n/a | 0 / 0 / 0 | 0.49 h |
| 42 | completed | 39.24% | ablation_training | star | 35,518 | 50.50% ± 2.52% | n/a | 0 / 0 / 0 | 0.56 h |

### Seed 2026 (run `76351652-d462-4730-8139-efeea1eb9400`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.88% | 40.73% ± 1.99% | 58.50% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 70.30% | 68.85% ± 0.00% | 70.63% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 35,518 | 46.42% | 46.32% ± 4.45% | 45.88% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 64.66% | 64.02% ± 0.00% | 62.65% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.88% | 37.71% | 40.73% | 37.49% | – | – | – |
| ablation_training | ablation_training | 70.30% | 70.30% | 68.85% | 68.85% | +29.42 | +29.42 | – |
| ablation_training | ablation_training | 46.42% | 41.97% | 46.32% | 42.47% | -23.87 | +5.54 | – |
| ablation_training | ablation_training | 64.66% | 64.66% | 64.02% | 64.02% | +18.24 | +23.79 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=mesh, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 70.30%, test 68.85%, installed.

### Seed 17 (run `20f62733-e831-4704-a4d3-83c4ddd615f6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 34.67% | 34.58% ± 3.35% | 35.89% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 35,518 | 34.94% | 34.81% ± 5.24% | 69.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 35,518 | 26.13% | 26.24% ± 6.39% | 67.14% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 35,518 | 25.56% | 25.72% ± 6.98% | 68.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 34.67% | 31.27% | 34.58% | 31.15% | – | – | – |
| ablation_training | ablation_training | 34.94% | 28.09% | 34.81% | 28.17% | +0.27 | +0.27 | – |
| ablation_training | ablation_training | 26.13% | 13.59% | 26.24% | 13.48% | -8.81 | -8.55 | – |
| ablation_training | ablation_training | 25.56% | 16.67% | 25.72% | 16.57% | -0.57 | -9.11 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker5), global val 42.22%, test 41.97%, installed.

### Seed 42 (run `02800bb9-f833-4841-8631-d25782b254ae`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 39.21% | 39.24% ± 5.82% | 56.72% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 35,518 | 50.55% | 50.50% ± 2.52% | 63.25% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 35,518 | 38.25% | 37.81% ± 7.07% | 57.52% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 35,518 | 37.00% | 36.96% ± 4.98% | 55.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 39.21% | 30.97% | 39.24% | 30.60% | – | – | – |
| ablation_training | ablation_training | 50.55% | 45.99% | 50.50% | 45.65% | +11.34 | +11.34 | – |
| ablation_training | ablation_training | 38.25% | 27.67% | 37.81% | 27.34% | -12.30 | -0.96 | – |
| ablation_training | ablation_training | 37.00% | 30.84% | 36.96% | 30.41% | -1.25 | -2.21 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker5), global val 53.43%, test 53.79%, installed.
