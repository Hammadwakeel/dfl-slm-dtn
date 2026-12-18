# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-18 19:44 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 77.86% ± 2.29 |
| Best model test accuracy | 81.43% ± 2.35 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 85.70% ± 0.51 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 78.69% | ablation_training | bidirectional_ring | 129,770 | 81.13% ± 7.98% | n/a | 0 / 0 / 0 | 0.31 h |
| 17 | completed | 80.16% | ablation_training | bidirectional_ring | 28,810 | 84.45% ± 1.19% | n/a | 0 / 0 / 0 | 0.29 h |
| 42 | completed | 74.72% | ablation_training | chain | 28,810 | 78.71% ± 4.79% | n/a | 0 / 0 / 0 | 0.32 h |

### Seed 2026 (run `9c100512-8b52-47ac-879b-735ebf6407ed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.05% | 78.69% ± 2.59% | 87.39% |
| ablation_training | completed | star | large-cnn3-lr0.3x-bs32 | 129,770 | 81.42% | 80.64% ± 5.93% | 92.06% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr3x-bs64 | 129,770 | 81.51% | 80.94% ± 7.56% | 91.10% |
| ablation_training | completed | bidirectional_ring | large-cnn3-lr3x-bs64 | 129,770 | 81.56% | 81.13% ± 7.98% | 91.53% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.05% | 74.48% | 78.69% | 74.27% | – | – | – |
| ablation_training | ablation_training | 81.42% | 66.80% | 80.64% | 65.56% | +2.36 | +2.36 | – |
| ablation_training | ablation_training | 81.51% | 62.53% | 80.94% | 62.04% | +0.10 | +2.46 | – |
| ablation_training | ablation_training | 81.56% | 61.58% | 81.13% | 61.07% | +0.04 | +2.50 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=large, topology=star, aggregation=fedavg, sync_mode=async, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=large, topology=bidirectional_ring, aggregation=fedavg, sync_mode=async, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=large, topology=bidirectional_ring, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker5), global val 86.80%, test 85.45%, installed.

### Seed 17 (run `0ee4c90c-3e62-4661-95bd-8cf0a93b7d16`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.16% | 80.16% ± 2.59% | 83.04% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 83.28% | 82.58% ± 1.34% | 84.66% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 84.30% | 83.38% ± 1.43% | 86.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 28,810 | 85.24% | 84.45% ± 1.19% | 86.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.16% | 78.10% | 80.16% | 77.11% | – | – | – |
| ablation_training | ablation_training | 83.28% | 81.72% | 82.58% | 79.99% | +2.11 | +2.11 | – |
| ablation_training | ablation_training | 84.30% | 81.52% | 83.38% | 81.35% | +1.02 | +3.14 | – |
| ablation_training | ablation_training | 85.24% | 82.67% | 84.45% | 82.90% | +0.94 | +4.08 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=small, topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=bidirectional_ring, aggregation=metropolis, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker8), global val 87.37%, test 86.41%, installed.

### Seed 42 (run `b3238d09-7200-423c-8ad6-752ca5a6a57a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 74.82% | 74.72% ± 6.39% | 87.02% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 28,810 | 78.27% | 78.02% ± 6.49% | 85.47% |
| ablation_training | completed | chain | baseline-lr3x-bs32 | 28,810 | 73.78% | 73.45% ± 11.01% | 82.68% |
| ablation_training | completed | chain | baseline-lr1x-bs64 | 28,810 | 78.96% | 78.71% ± 4.79% | 86.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.82% | 62.58% | 74.72% | 62.12% | – | – | – |
| ablation_training | ablation_training | 78.27% | 65.73% | 78.02% | 64.76% | +3.45 | +3.45 | – |
| ablation_training | ablation_training | 73.78% | 54.17% | 73.45% | 54.36% | -4.49 | -1.04 | – |
| ablation_training | ablation_training | 78.96% | 67.78% | 78.71% | 67.96% | +5.19 | +4.14 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=small, topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker5), global val 85.52%, test 85.23%, installed.
