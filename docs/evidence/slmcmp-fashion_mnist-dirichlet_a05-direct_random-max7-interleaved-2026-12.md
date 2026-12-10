# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 13:45 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | direct_random |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.06% ± 2.13 |
| Best model test accuracy | 87.36% ± 1.43 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.82% ± 0.52 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.16% | ablation_training | directed_ring | 129,770 | 85.62% ± 1.88% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 79.95% | ablation_training | exponential | 129,770 | 87.32% ± 1.10% | n/a | 0 / 0 / 0 | 0.22 h |
| 42 | completed | 75.08% | ablation_training | mesh | 129,770 | 89.13% ± 0.48% | n/a | 0 / 0 / 0 | 0.22 h |

### Seed 2026 (run `9cf96de3-6f2f-4408-b5a8-9af74a1624f0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.33% | 79.16% ± 2.28% | 86.24% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 129,770 | 86.09% | 85.62% ± 1.88% | 91.83% |
| ablation_training | completed | star | large-cnn3-lr1x-bs32 | 129,770 | 84.97% | 84.58% ± 2.27% | 91.41% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.33% | 76.27% | 79.16% | 76.07% | – | – | – |
| ablation_training | ablation_training | 86.09% | 81.67% | 85.62% | 81.76% | +6.76 | +6.76 | – |
| ablation_training | ablation_training | 84.97% | 81.63% | 84.58% | 81.88% | -1.12 | +5.64 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=directed_ring, aggregation=uniform, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=star, aggregation=trimmed_mean, sync_mode=sync, lr_factor=1.0, batch_size=32.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker2), global val 89.15%, test 88.31%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker5 to check training status: <urlopen error timed out>

### Seed 17 (run `9a860c6e-4cb6-4792-aadc-753d73110958`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.56% | 79.95% ± 2.38% | 82.31% |
| ablation_training | completed | exponential | large-cnn3-lr0.3x-bs64 | 129,770 | 87.95% | 87.32% ± 1.10% | 91.33% |
| ablation_training | completed | chain | baseline-lr3x-bs64 | 28,810 | 70.26% | 69.55% ± 10.74% | 76.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.56% | 77.10% | 79.95% | 76.98% | – | – | – |
| ablation_training | ablation_training | 87.95% | 85.63% | 87.32% | 84.96% | +7.39 | +7.39 | – |
| ablation_training | ablation_training | 70.26% | 48.08% | 69.55% | 47.40% | -17.69 | -10.30 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=exponential, aggregation=trimmed_mean, sync_mode=semi_sync, lr_factor=0.3, batch_size=64.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=small, topology=chain, aggregation=metropolis, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker7), global val 89.58%, test 88.63%, installed.

### Seed 42 (run `ea4567a6-046d-4958-90ea-f2ef0267a556`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 75.37% | 75.08% ± 5.96% | 85.71% |
| ablation_training | completed | star | large-cnn3-lr0.3x-bs32 | 129,770 | 85.86% | 85.98% ± 2.71% | 91.82% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 129,770 | 89.25% | 89.13% ± 0.48% | 90.03% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 75.37% | 62.58% | 75.08% | 62.26% | – | – | – |
| ablation_training | ablation_training | 85.86% | 79.33% | 85.98% | 79.69% | +10.49 | +10.49 | – |
| ablation_training | ablation_training | 89.25% | 88.25% | 89.13% | 88.42% | +3.40 | +13.89 | – |

Agent decisions:

1. ablation_training chosen by policy_direct_random: Random configuration 1/2: model=large, topology=star, aggregation=uniform, sync_mode=sync, lr_factor=0.3, batch_size=32.
1. ablation_training chosen by policy_direct_random: Random configuration 2/2: model=large, topology=mesh, aggregation=trimmed_mean, sync_mode=async, lr_factor=3.0, batch_size=64.
1. finish_workflow chosen by policy_direct_random: 2 of 2 configurations trained (direct_random).

Model left on every worker: ablation_training (worker3), global val 89.78%, test 89.53%, installed.
