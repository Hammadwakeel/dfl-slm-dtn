# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-17 16:45 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | femnist |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 68.95% ± 0.55 |
| Best model test accuracy | 75.04% ± 0.91 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 76.71% ± 1.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.17% | ablation_training | directed_ring | 133,150 | 73.82% ± 1.03% | n/a | 0 / 0 / 0 | 0.28 h |
| 17 | completed | 69.36% | ablation_training | directed_ring | 133,150 | 76.02% ± 1.43% | n/a | 0 / 0 / 0 | 0.28 h |
| 42 | completed | 69.32% | ablation_training | directed_ring | 133,150 | 75.26% ± 2.41% | n/a | 0 / 0 / 0 | 0.27 h |

### Seed 2026 (run `b06d6190-d5b5-40d4-8d95-5aa2945ed311`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.52% | 68.17% ± 1.42% | 76.93% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 133,150 | 74.10% | 73.82% ± 1.03% | 80.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.52% | 66.28% | 68.17% | 66.00% | – | – | – |
| ablation_training | ablation_training | 74.10% | 72.11% | 73.82% | 71.84% | +5.58 | +5.58 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved; trying a different topology
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: ablation_training (worker5), global val 75.93%, test 75.16%, installed.

### Seed 17 (run `1b326f7b-b500-48f1-b65e-9a340580e59a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.30% | 69.36% ± 3.02% | 75.43% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 133,150 | 76.18% | 76.02% ± 1.43% | 80.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.30% | 64.58% | 69.36% | 64.35% | – | – | – |
| ablation_training | ablation_training | 76.18% | 73.66% | 76.02% | 73.69% | +6.88 | +6.88 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved; trying a different topology
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: ablation_training (worker7), global val 78.73%, test 77.73%, installed.

### Seed 42 (run `2c7b957e-4afd-4c52-9d02-ccf54a3cf1a8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.68% | 69.32% ± 3.35% | 78.13% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 133,150 | 75.69% | 75.26% ± 2.41% | 81.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.68% | 62.73% | 69.32% | 62.98% | – | – | – |
| ablation_training | ablation_training | 75.69% | 71.16% | 75.26% | 70.79% | +6.00 | +6.00 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: to explore a different configuration with potentially higher accuracy
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Trial 1 already trained and better accuracy achieved.

Model left on every worker: ablation_training (worker6), global val 77.96%, test 77.25%, installed.
