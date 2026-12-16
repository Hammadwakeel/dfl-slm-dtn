# Agentic end-to-end supervisor runs: CIFAR100, 3 seeds

Generated 2026-12-16 00:02 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar100 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a01 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 19.48% ± 0.60 |
| Best model test accuracy | 20.66% ± 1.27 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 23.16% ± 0.79 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 20.28% | Baseline | directed_ring | 347,524 | 20.28% ± 1.32% | n/a | 0 / 0 / 0 | 2.86 h |
| 17 | completed | 18.83% | ablation_training | mesh | 136,420 | 22.36% ± 0.68% | n/a | 0 / 0 / 0 | 1.81 h |
| 42 | completed | 19.32% | ablation_training | directed_ring | 347,524 | 19.33% ± 2.31% | n/a | 0 / 0 / 0 | 3.41 h |

### Seed 2026 (run `484ce65c-2ab0-4e22-ad90-a32e72d01653`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 20.43% | 20.28% ± 1.32% | 30.46% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 19.74% | 20.03% ± 1.32% | 29.94% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 19.81% | 20.15% ± 1.00% | 29.43% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 20.19% | 20.32% ± 1.18% | 29.13% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 20.43% | 17.80% | 20.28% | 17.76% | – | – | – |
| ablation_training | ablation_training | 19.74% | 17.32% | 20.03% | 18.08% | -0.69 | -0.69 | – |
| ablation_training | ablation_training | 19.81% | 18.18% | 20.15% | 18.06% | +0.07 | -0.62 | – |
| ablation_training | ablation_training | 20.19% | 17.72% | 20.32% | 18.51% | +0.38 | -0.24 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. finish_workflow chosen by policy_slm_direct: 3 of 3 configurations trained (slm_direct).

Model left on every worker: Baseline (worker7), global val 23.16%, test 22.42%, installed.

### Seed 17 (run `cd45c44e-dcb5-4d80-830b-5f82c12960b3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.23% | 18.83% ± 1.42% | 24.14% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 136,420 | 23.20% | 22.36% ± 0.68% | 22.14% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 136,420 | 18.39% | 18.48% ± 0.03% | 18.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.23% | 17.18% | 18.83% | 16.64% | – | – | – |
| ablation_training | ablation_training | 23.20% | 21.78% | 22.36% | 20.78% | +3.96 | +3.96 | – |
| ablation_training | ablation_training | 18.39% | 18.26% | 18.48% | 18.44% | -4.81 | -0.85 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it achieves higher accuracy despite sending more data per round.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.2319 and the observed performance degradation with other hyperparameters.

Model left on every worker: ablation_training (worker7), global val 23.58%, test 22.81%, installed.

### Seed 42 (run `e59fedb2-a359-4b00-a5da-68f378fe4456`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 347,524 | 19.16% | 19.32% ± 2.36% | 32.16% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 19.18% | 19.27% ± 2.34% | 32.05% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 18.73% | 18.85% ± 2.18% | 32.87% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs8 | 347,524 | 19.19% | 19.33% ± 2.31% | 31.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 19.16% | 15.52% | 19.32% | 16.17% | – | – | – |
| ablation_training | ablation_training | 19.18% | 15.78% | 19.27% | 16.05% | +0.02 | +0.02 | – |
| ablation_training | ablation_training | 18.73% | 15.92% | 18.85% | 16.27% | -0.45 | -0.43 | – |
| ablation_training | ablation_training | 19.19% | 15.92% | 19.33% | 16.11% | +0.45 | +0.03 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. finish_workflow chosen by policy_slm_direct: 3 of 3 configurations trained (slm_direct).

Model left on every worker: ablation_training (worker3), global val 25.00%, test 24.26%, installed.
