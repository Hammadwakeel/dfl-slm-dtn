# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 17:31 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | config_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 89.12% ± 0.75 |
| Best model test accuracy | 90.91% ± 1.13 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.19% ± 0.94 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.91% | Baseline | directed_ring | 28,294 | 89.91% ± 1.39% | n/a | 0 / 0 / 0 | 0.13 h |
| 17 | completed | 88.11% | ablation_training | mesh | 28,294 | 90.33% ± 0.00% | n/a | 0 / 0 / 0 | 0.14 h |
| 42 | completed | 89.33% | ablation_training | mesh | 28,294 | 92.50% ± 0.00% | n/a | 0 / 0 / 0 | 0.15 h |

### Seed 2026 (run `0202926e-fb0d-4d14-a7df-f270932a1153`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.99% | 89.91% ± 1.39% | 96.14% |
| ablation_training | completed | directed_ring | baseline-lr3x-bs32 | 28,294 | 93.89% | 89.76% ± 1.44% | 95.13% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,294 | 93.16% | 89.41% ± 1.58% | 95.16% |
| ablation_training | completed | directed_ring | baseline-lr0.3x-bs32 | 28,294 | 92.56% | 88.24% ± 3.10% | 95.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.99% | 89.40% | 89.91% | 86.77% | – | – | – |
| ablation_training | ablation_training | 93.89% | 89.27% | 89.76% | 87.07% | -0.10 | -0.10 | – |
| ablation_training | ablation_training | 93.16% | 90.62% | 89.41% | 87.51% | -0.73 | -0.83 | – |
| ablation_training | ablation_training | 92.56% | 86.14% | 88.24% | 82.63% | -0.59 | -1.43 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=directed_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=chain, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=directed_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: Baseline (worker1), global val 96.33%, test 90.74%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker3 to check training status: <urlopen error timed out>

### Seed 17 (run `da50ad51-568d-46d8-9b08-7c9041fab9c2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 92.00% | 88.11% ± 3.57% | 97.05% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.38% | 90.33% ± 0.00% | 95.11% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 94.02% | 88.84% ± 0.00% | 93.53% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 28,294 | 88.08% | 84.17% ± 5.89% | 91.48% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.00% | 85.87% | 88.11% | 83.07% | – | – | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 90.33% | 90.33% | +3.38 | +3.38 | – |
| ablation_training | ablation_training | 94.02% | 94.02% | 88.84% | 88.84% | -1.36 | +2.02 | – |
| ablation_training | ablation_training | 88.08% | 77.85% | 84.17% | 72.31% | -5.94 | -3.92 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=mesh, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 95.38%, test 90.33%, installed.

### Seed 42 (run `49deb7ad-db38-43c4-88fe-3733465a6be4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.77% | 89.33% ± 2.51% | 96.18% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.79% | 92.50% ± 0.00% | 95.08% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 28,294 | 86.85% | 83.19% ± 4.57% | 94.07% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 28,294 | 94.43% | 91.35% ± 0.00% | 93.42% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.77% | 88.86% | 89.33% | 83.81% | – | – | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 92.50% | 92.50% | +2.02 | +2.02 | – |
| ablation_training | ablation_training | 86.85% | 79.62% | 83.19% | 75.94% | -8.93 | -6.91 | – |
| ablation_training | ablation_training | 94.43% | 94.43% | 91.35% | 91.35% | +7.57 | +0.66 | – |

Agent decisions:

1. ablation_training chosen by policy_config_random: Random configuration trial 1/3: topology=mesh, aggregation=fedavg, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_config_random: Random configuration trial 2/3: topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_config_random: Random configuration trial 3/3: topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_config_random: 3 of 3 configurations trained (config_random).

Model left on every worker: ablation_training (worker1), global val 95.79%, test 92.50%, installed.
