# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-29 00:24 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 55.91% ± 5.01 |
| Best model test accuracy | 66.89% ± 12.86 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.52% ± 4.84 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 57.78% | ablation_training | star | 28,294 | 78.92% ± 4.03% | n/a | 0 / 0 / 0 | 0.14 h |
| 17 | completed | 49.05% | Baseline | directed_ring | 28,294 | 49.05% ± 16.53% | n/a | 0 / 0 / 0 | 0.17 h |
| 42 | completed | 60.88% | ablation_training | mesh | 28,294 | 72.68% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |

### Seed 2026 (run `af1df440-d92e-459e-9a57-c8c5deacc828`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 59.29% | 57.78% ± 17.65% | 79.45% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,294 | 66.29% | 65.03% ± 13.48% | 98.22% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,294 | 81.50% | 78.92% ± 4.03% | 67.38% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,294 | 55.60% | 53.02% ± 16.13% | 84.21% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 59.29% | 30.84% | 57.78% | 32.34% | – | – | – |
| ablation_training | ablation_training | 66.29% | 46.06% | 65.03% | 45.74% | +7.00 | +7.00 | – |
| ablation_training | ablation_training | 81.50% | 73.23% | 78.92% | 71.80% | +15.22 | +22.21 | – |
| ablation_training | ablation_training | 55.60% | 27.04% | 53.02% | 23.96% | -25.90 | -3.69 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=metropolis, sync_mode=async, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker2), global val 87.50%, test 84.53%, installed.

### Seed 17 (run `885c01b7-71f1-4688-86d7-db649cb5edda`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 50.48% | 49.05% ± 16.53% | 78.65% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,294 | 46.43% | 44.85% ± 6.93% | 70.64% |
| ablation_training | completed | star | baseline-lr3x-bs32 | 28,294 | 39.72% | 38.74% ± 11.95% | 80.99% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 28,294 | 49.15% | 48.48% ± 18.88% | 98.63% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.48% | 34.24% | 49.05% | 33.32% | – | – | – |
| ablation_training | ablation_training | 46.43% | 32.47% | 44.85% | 33.42% | -4.04 | -4.04 | – |
| ablation_training | ablation_training | 39.72% | 18.07% | 38.74% | 16.66% | -6.71 | -10.75 | – |
| ablation_training | ablation_training | 49.15% | 32.07% | 48.48% | 31.93% | +9.43 | -1.32 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=chain, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=uniform, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker8), global val 78.80%, test 78.35%, installed.

### Seed 42 (run `d1aa7675-ebb7-49c4-bd0a-688e606a6253`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 61.96% | 60.88% ± 10.26% | 86.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 75.54% | 72.68% ± 0.00% | 69.69% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 48.35% | 47.89% ± 8.94% | 80.53% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 28,294 | 45.47% | 45.94% ± 7.87% | 83.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 61.96% | 43.48% | 60.88% | 41.43% | – | – | – |
| ablation_training | ablation_training | 75.54% | 75.54% | 72.68% | 72.68% | +13.59 | +13.59 | – |
| ablation_training | ablation_training | 48.35% | 32.20% | 47.89% | 33.36% | -27.19 | -13.60 | – |
| ablation_training | ablation_training | 45.47% | 31.93% | 45.94% | 32.00% | -2.89 | -16.49 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=star, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 75.54%, test 72.68%, installed.
