# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 21:49 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | bo_tpe |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 93.77% ± 1.80 |
| Best model test accuracy | 95.31% ± 1.56 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 97.80% ± 0.79 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.56% | ablation_training | star | 32,794 | 97.20% ± 0.77% | n/a | 0 / 0 / 0 | 0.30 h |
| 17 | completed | 91.30% | ablation_training | bidirectional_ring | 32,794 | 93.39% ± 3.50% | n/a | 0 / 0 / 0 | 0.42 h |
| 42 | completed | 94.46% | ablation_training | bidirectional_ring | 32,794 | 95.33% ± 2.92% | n/a | 0 / 0 / 0 | 0.37 h |

### Seed 2026 (run `b358ae17-40f2-4a39-b9d7-c22e9b5072ba`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.90% | 95.56% ± 1.67% | 97.35% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 96.74% | 97.20% ± 0.77% | 98.00% |
| ablation_training | completed | star | baseline-lr3x-bs64 | 32,794 | 96.63% | 97.35% ± 0.63% | 97.09% |
| ablation_training | completed | star | baseline-lr0.3x-bs64 | 32,794 | 94.80% | 95.84% ± 0.94% | 96.89% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.90% | 91.57% | 95.56% | 92.39% | – | – | – |
| ablation_training | ablation_training | 96.74% | 95.43% | 97.20% | 95.99% | +1.84 | +1.84 | – |
| ablation_training | ablation_training | 96.63% | 95.70% | 97.35% | 96.34% | -0.11 | +1.73 | – |
| ablation_training | ablation_training | 94.80% | 93.38% | 95.84% | 94.70% | -1.84 | -0.10 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=star, aggregation=uniform, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=3.0, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=star, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=64.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker1), global val 98.05%, test 98.46%, installed.

### Seed 17 (run `9969297b-40b5-48c3-9d1e-5046330b4541`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 90.93% | 91.30% ± 4.11% | 97.37% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 93.24% | 93.09% ± 3.74% | 97.75% |
| ablation_training | completed | chain | baseline-lr0.3x-bs32 | 32,794 | 89.81% | 89.81% ± 7.21% | 97.89% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs32 | 32,794 | 93.45% | 93.39% ± 3.50% | 97.94% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.93% | 86.20% | 91.30% | 86.70% | – | – | – |
| ablation_training | ablation_training | 93.24% | 86.46% | 93.09% | 86.32% | +2.32 | +2.32 | – |
| ablation_training | ablation_training | 89.81% | 74.66% | 89.81% | 74.93% | -3.44 | -1.12 | – |
| ablation_training | ablation_training | 93.45% | 87.45% | 93.39% | 86.93% | +3.64 | +2.52 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=bidirectional_ring, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=chain, aggregation=metropolis, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=semi_sync, lr_factor=0.3, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker4), global val 96.77%, test 96.68%, installed.

### Seed 42 (run `059fbad2-145c-4b55-8f94-b1fcb80ffa4b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.08% | 94.46% ± 3.25% | 95.53% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 32,794 | 95.19% | 95.33% ± 2.92% | 96.02% |
| ablation_training | completed | bidirectional_ring | baseline-lr0.3x-bs64 | 32,794 | 92.00% | 92.35% ± 3.46% | 94.98% |
| ablation_training | completed | bidirectional_ring | baseline-lr3x-bs32 | 32,794 | 94.33% | 94.66% ± 3.69% | 94.64% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.08% | 86.51% | 94.46% | 87.26% | – | – | – |
| ablation_training | ablation_training | 95.19% | 89.90% | 95.33% | 90.09% | +1.11 | +1.11 | – |
| ablation_training | ablation_training | 92.00% | 87.00% | 92.35% | 87.13% | -3.19 | -2.08 | – |
| ablation_training | ablation_training | 94.33% | 88.20% | 94.66% | 88.57% | +2.33 | +0.24 | – |

Agent decisions:

1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 1/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 2/3: topology=bidirectional_ring, aggregation=uniform, sync_mode=async, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_bo_tpe: TPE configuration trial 3/3: topology=bidirectional_ring, aggregation=fedavg, sync_mode=semi_sync, lr_factor=3.0, batch_size=32.
1. finish_workflow chosen by policy_bo_tpe: 3 of 3 configurations trained (bo_tpe).

Model left on every worker: ablation_training (worker7), global val 97.72%, test 98.25%, installed.
