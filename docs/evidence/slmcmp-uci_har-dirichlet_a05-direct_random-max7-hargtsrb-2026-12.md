# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:15 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.87% ± 1.55 |
| Best model test accuracy | 90.19% ± 0.97 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.05% ± 0.86 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 86.26% | ablation_training | exponential | 129,510 | 91.37% ± 1.27% | n/a | 0 / 0 / 0 | 0.12 h |
| 17 | completed | 85.35% | ablation_training | mesh | 129,510 | 90.21% ± 0.12% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 89.00% | Baseline | directed_ring | 28,294 | 89.00% ± 2.40% | n/a | 0 / 0 / 0 | 0.12 h |

### Seed 2026 (run `4dafb59f-3c10-49dd-803a-12e14d5fc428`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.91% | 86.26% ± 7.05% | 92.51% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs32 | 129,510 | 96.14% | 91.37% ± 1.27% | 95.89% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 28,294 | 88.13% | 83.92% ± 5.26% | 91.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.91% | 74.32% | 86.26% | 69.66% | – | – | – |
| ablation_training | ablation_training | 96.14% | 94.97% | 91.37% | 88.39% | +6.23 | +6.23 | – |
| ablation_training | ablation_training | 88.13% | 79.62% | 83.92% | 73.70% | -8.02 | -1.78 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=directed_ring, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker6), global val 96.74%, test 91.01%, installed.

### Seed 17 (run `a20d66a0-9db1-40a8-a9bb-0a6f9edd81d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.10% | 85.35% ± 4.13% | 93.22% |
| ablation_training | completed | chain | large-cnn3-lr3x-bs32 | 129,510 | 94.23% | 89.79% ± 3.09% | 96.09% |
| ablation_training | completed | mesh | large-cnn3-lr0.3x-bs32 | 129,510 | 95.16% | 90.21% ± 0.12% | 94.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.10% | 80.84% | 85.35% | 78.52% | – | – | – |
| ablation_training | ablation_training | 94.23% | 89.95% | 89.79% | 85.88% | +3.12 | +3.12 | – |
| ablation_training | ablation_training | 95.16% | 94.97% | 90.21% | 90.02% | +0.93 | +4.06 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=chain, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 95.52%, test 90.02%, installed.

### Seed 42 (run `4c78fca7-817d-4736-9f18-a4a49ddbea61`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.49% | 89.00% ± 2.40% | 94.97% |
| ablation_training | completed | chain | large-cnn3-lr3x-bs32 | 129,510 | 90.12% | 86.69% ± 5.53% | 97.41% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 92.20% | 89.99% ± 0.63% | 91.62% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.49% | 87.36% | 89.00% | 83.54% | – | – | – |
| ablation_training | ablation_training | 90.12% | 78.40% | 86.69% | 72.55% | -2.38 | -2.38 | – |
| ablation_training | ablation_training | 92.20% | 90.90% | 89.99% | 88.33% | +2.09 | -0.29 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=mesh, aggregation=metropolis, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: Baseline (worker1), global val 94.84%, test 92.13%, installed.
