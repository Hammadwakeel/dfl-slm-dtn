# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-25 21:32 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 40.02% ± 3.13 |
| Best model test accuracy | 43.27% ± 5.27 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 57.66% ± 5.27 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 35.82% | Baseline | directed_ring | 28,810 | 35.82% ± 15.29% | n/a | 0 / 0 / 0 | 0.40 h |
| 17 | completed | 40.93% | ablation_training | chain | 28,810 | 47.26% ± 9.28% | n/a | 0 / 0 / 0 | 0.39 h |
| 42 | completed | 43.32% | ablation_training | directed_ring | 28,810 | 46.74% ± 7.20% | n/a | 0 / 0 / 0 | 0.45 h |

### Seed 2026 (run `b7e4399c-e88d-4887-8f92-9b1033a5fa98`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 36.00% | 35.82% ± 15.29% | 58.46% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 25.94% | 25.95% ± 11.18% | 51.79% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,810 | 26.18% | 26.05% ± 11.72% | 72.03% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 31.32% | 31.07% ± 8.63% | 71.84% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 36.00% | 12.55% | 35.82% | 12.44% | – | – | – |
| ablation_training | ablation_training | 25.94% | 15.08% | 25.95% | 15.26% | -10.06 | -10.06 | – |
| ablation_training | ablation_training | 26.18% | 10.00% | 26.05% | 10.00% | +0.25 | -9.82 | – |
| ablation_training | ablation_training | 31.32% | 22.55% | 31.07% | 21.53% | +5.14 | -4.68 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker3), global val 53.97%, test 54.05%, installed.

### Seed 17 (run `7420d426-9af1-4021-a1f3-f51660d5bf5c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 41.12% | 40.93% ± 6.48% | 72.97% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 28,810 | 47.75% | 47.26% ± 9.28% | 80.46% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,810 | 34.11% | 33.77% ± 5.14% | 43.49% |
| ablation_training | completed | star | baseline-lr0.3x-bs32 | 28,810 | 36.90% | 36.87% ± 7.44% | 82.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 41.12% | 29.32% | 40.93% | 28.97% | – | – | – |
| ablation_training | ablation_training | 47.75% | 33.95% | 47.26% | 33.73% | +6.63 | +6.63 | – |
| ablation_training | ablation_training | 34.11% | 25.27% | 33.77% | 25.29% | -13.64 | -7.01 | – |
| ablation_training | ablation_training | 36.90% | 26.63% | 36.87% | 26.46% | +2.80 | -4.22 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker7), global val 65.57%, test 65.11%, installed.

### Seed 42 (run `d4ece280-ec9a-4aae-8338-d0905ce6d85c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 43.62% | 43.32% ± 9.21% | 45.29% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 28,810 | 35.12% | 34.73% ± 11.58% | 44.04% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,810 | 35.16% | 35.08% ± 10.67% | 54.02% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 28,810 | 47.02% | 46.74% ± 7.20% | 51.93% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.62% | 29.77% | 43.32% | 29.73% | – | – | – |
| ablation_training | ablation_training | 35.12% | 16.37% | 34.73% | 16.32% | -8.50 | -8.50 | – |
| ablation_training | ablation_training | 35.16% | 21.35% | 35.08% | 21.21% | +0.04 | -8.46 | – |
| ablation_training | ablation_training | 47.02% | 30.33% | 46.74% | 30.03% | +11.86 | +3.40 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker3), global val 54.57%, test 53.83%, installed.
