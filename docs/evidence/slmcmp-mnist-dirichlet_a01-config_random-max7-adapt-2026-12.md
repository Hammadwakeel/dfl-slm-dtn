# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-25 13:15 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 54.04% ± 6.24 |
| Best model test accuracy | 58.30% ± 9.66 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 67.18% ± 10.69 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 60.58% | ablation_training | star | 32,794 | 71.15% ± 7.14% | n/a | 0 / 0 / 0 | 0.29 h |
| 17 | completed | 45.64% | ablation_training | bidirectional_ring | 32,794 | 47.86% ± 6.14% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 55.89% | Baseline | directed_ring | 32,794 | 55.89% ± 6.07% | n/a | 0 / 0 / 0 | 0.39 h |

### Seed 2026 (run `9af561fd-4d7c-42d9-b3a2-07cd29ac080f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 59.99% | 60.58% ± 10.80% | 75.92% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 67.69% | 68.18% ± 7.21% | 89.87% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs64 | 32,794 | 60.95% | 61.88% ± 7.78% | 78.06% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 32,794 | 70.60% | 71.15% ± 7.14% | 85.47% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.99% | 47.66% | 60.58% | 47.82% | – | – | – |
| ablation_training | ablation_training | 67.69% | 55.39% | 68.18% | 54.93% | +7.70 | +7.70 | – |
| ablation_training | ablation_training | 60.95% | 53.31% | 61.88% | 54.16% | -6.74 | +0.96 | – |
| ablation_training | ablation_training | 70.60% | 60.54% | 71.15% | 60.77% | +9.64 | +10.60 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 81.95%, test 82.30%, installed.

### Seed 17 (run `8cad7e37-0ae0-4b84-b28f-81e05c3bcf9a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 45.34% | 45.64% ± 5.82% | 67.63% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 45.20% | 45.36% ± 4.79% | 73.73% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 47.49% | 47.86% ± 6.14% | 78.95% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs64 | 32,794 | 43.54% | 43.64% ± 6.22% | 97.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 45.34% | 37.64% | 45.64% | 37.87% | – | – | – |
| ablation_training | ablation_training | 45.20% | 37.91% | 45.36% | 37.65% | -0.14 | -0.14 | – |
| ablation_training | ablation_training | 47.49% | 38.54% | 47.86% | 39.36% | +2.29 | +2.15 | – |
| ablation_training | ablation_training | 43.54% | 37.02% | 43.64% | 37.15% | -3.95 | -1.80 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker5), global val 60.38%, test 59.51%, installed.

### Seed 42 (run `075b6466-1917-40ec-9ebd-ca25d2760a80`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.82% | 55.89% ± 6.07% | 77.54% |
| ablation_training | completed | chain | baseline-lr0.3x-bs64 | 32,794 | 45.13% | 45.50% ± 15.29% | 81.40% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 54.29% | 53.85% ± 9.40% | 60.36% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs64 | 32,794 | 54.16% | 54.41% ± 7.31% | 78.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.82% | 39.97% | 55.89% | 40.02% | – | – | – |
| ablation_training | ablation_training | 45.13% | 11.24% | 45.50% | 11.35% | -10.69 | -10.69 | – |
| ablation_training | ablation_training | 54.29% | 34.42% | 53.85% | 34.13% | +9.15 | -1.54 | – |
| ablation_training | ablation_training | 54.16% | 35.74% | 54.41% | 35.74% | -0.13 | -1.66 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=async, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker2), global val 59.06%, test 59.72%, installed.
