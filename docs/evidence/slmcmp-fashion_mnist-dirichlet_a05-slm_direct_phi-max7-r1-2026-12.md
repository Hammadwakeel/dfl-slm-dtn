# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-17 13:22 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.40% ± 2.06 |
| Best model test accuracy | 84.27% ± 0.84 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 87.09% ± 0.24 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.08% | ablation_training | directed_ring | 129,770 | 84.32% ± 2.08% | n/a | 0 / 0 / 0 | 0.24 h |
| 17 | completed | 79.61% | ablation_training | directed_ring | 129,770 | 85.27% ± 1.95% | n/a | 0 / 0 / 0 | 0.21 h |
| 42 | completed | 75.50% | ablation_training | directed_ring | 129,770 | 83.21% ± 3.67% | n/a | 0 / 0 / 0 | 0.17 h |

### Seed 2026 (run `dbd0032d-8971-46ac-9ebc-540c52602876`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.25% | 80.08% ± 2.08% | 87.29% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 129,770 | 84.71% | 84.32% ± 2.08% | 90.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.25% | 76.33% | 80.08% | 76.59% | – | – | – |
| ablation_training | ablation_training | 84.71% | 81.20% | 84.32% | 80.98% | +4.46 | +4.46 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved, trying a different topology with larger model
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Trial 1 improved accuracy but used the same configuration as the best so far.

Model left on every worker: ablation_training (worker2), global val 88.20%, test 87.43%, installed.

### Seed 17 (run `1a935f9f-2130-4e06-949c-fb724d13c696`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.25% | 79.61% ± 3.16% | 82.44% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 129,770 | 85.93% | 85.27% ± 1.95% | 88.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.25% | 76.28% | 79.61% | 75.58% | – | – | – |
| ablation_training | ablation_training | 85.93% | 81.98% | 85.27% | 81.73% | +5.68 | +5.68 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved, trying a different topology
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: ablation_training (worker4), global val 88.35%, test 86.93%, installed.

### Seed 42 (run `e6dfd801-9383-45cd-8e6a-46b7fba382c7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.03% | 75.50% ± 4.24% | 86.53% |
| ablation_training | completed | directed_ring | large-cnn3-lr1x-bs32 | 129,770 | 83.19% | 83.21% ± 3.67% | 90.98% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.03% | 67.38% | 75.50% | 65.95% | – | – | – |
| ablation_training | ablation_training | 83.19% | 76.37% | 83.21% | 77.02% | +7.16 | +7.16 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: baseline accuracy not improved; trying a different topology with the same model
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. The best configuration so far is already trained.

Model left on every worker: ablation_training (worker2), global val 87.12%, test 86.90%, installed.
