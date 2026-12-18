# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-18 17:59 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.13% ± 1.96 |
| Best model test accuracy | 97.93% ± 0.51 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.53% ± 0.29 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.09% | ablation_training | chain | 32,794 | 97.20% ± 0.73% | n/a | 0 / 0 / 0 | 0.36 h |
| 17 | completed | 91.45% | ablation_training | exponential | 129,770 | 98.31% ± 0.37% | n/a | 0 / 0 / 0 | 0.34 h |
| 42 | completed | 94.86% | ablation_training | exponential | 32,794 | 98.27% ± 0.28% | n/a | 0 / 0 / 0 | 0.31 h |

### Seed 2026 (run `b4eab43b-3c7c-4086-8925-b15f6c37b97e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.46% | 96.09% ± 1.02% | 97.87% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 94.91% | 95.39% ± 1.12% | 97.07% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 96.56% | 97.20% ± 0.73% | 97.58% |
| ablation_training | completed | chain | baseline-lr1x-bs32 | 32,794 | 93.67% | 94.35% ± 2.58% | 97.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.46% | 93.33% | 96.09% | 93.97% | – | – | – |
| ablation_training | ablation_training | 94.91% | 93.40% | 95.39% | 93.56% | -0.55 | -0.55 | – |
| ablation_training | ablation_training | 96.56% | 95.32% | 97.20% | 96.10% | +1.65 | +1.11 | – |
| ablation_training | ablation_training | 93.67% | 90.28% | 94.35% | 91.07% | -2.89 | -1.79 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=small, topology=chain, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=chain, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker4), global val 97.53%, test 98.13%, installed.

### Seed 17 (run `be2ec1a3-54f6-439b-b306-aa4150e2d15f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.35% | 91.45% ± 3.31% | 97.53% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 32,794 | 91.43% | 91.56% ± 3.55% | 95.37% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs32 | 129,770 | 97.78% | 97.88% ± 0.51% | 98.26% |
| ablation_training | completed | exponential | large-cnn3-lr3x-bs32 | 129,770 | 98.16% | 98.31% ± 0.37% | 98.60% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.35% | 87.18% | 91.45% | 87.12% | – | – | – |
| ablation_training | ablation_training | 91.43% | 86.53% | 91.56% | 86.98% | +0.08 | +0.08 | – |
| ablation_training | ablation_training | 97.78% | 96.70% | 97.88% | 97.10% | +6.35 | +6.43 | – |
| ablation_training | ablation_training | 98.16% | 97.28% | 98.31% | 97.74% | +0.39 | +6.81 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=large, topology=exponential, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=large, topology=exponential, aggregation=metropolis, sync_mode=sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker6), global val 98.68%, test 98.69%, installed.

Errors recorded during the run:

- ablation_training failed: Could not reach worker2 to check training status: <urlopen error timed out>

### Seed 42 (run `bf88b35f-2f5b-48cc-87c1-a77d24499a6e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.65% | 94.86% ± 3.46% | 95.33% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 95.12% | 95.33% ± 2.12% | 96.62% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs64 | 32,794 | 94.77% | 94.98% ± 2.52% | 96.28% |
| ablation_training | completed | exponential | baseline-lr3x-bs64 | 32,794 | 98.10% | 98.27% ± 0.28% | 98.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.65% | 86.66% | 94.86% | 86.59% | – | – | – |
| ablation_training | ablation_training | 95.12% | 91.30% | 95.33% | 91.26% | +0.47 | +0.47 | – |
| ablation_training | ablation_training | 94.77% | 89.70% | 94.98% | 89.67% | -0.35 | +0.12 | – |
| ablation_training | ablation_training | 98.10% | 97.60% | 98.27% | 97.91% | +3.33 | +3.45 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 1/3: model=small, topology=directed_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 2/3: model=small, topology=directed_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=1.0, batch_size=64.
1. ablation_training chosen by policy_direct_tpe: TPE over the SLM Agent's space 3/3: model=small, topology=exponential, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_direct_tpe: 3 of 3 configurations trained (direct_tpe).

Model left on every worker: ablation_training (worker7), global val 98.60%, test 98.78%, installed.
