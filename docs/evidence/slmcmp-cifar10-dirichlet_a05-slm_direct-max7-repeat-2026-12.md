# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-13 21:41 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.53% ± 0.51 |
| Best model test accuracy | 78.69% ± 4.03 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 78.65% ± 3.99 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.80% | ablation_training | mesh | 130,570 | 76.60% ± 0.03% | n/a | 0 / 0 / 0 | 1.83 h |
| 17 | completed | 69.89% | ablation_training | mesh | 130,570 | 75.14% ± 0.03% | n/a | 0 / 0 / 0 | 2.41 h |
| 42 | completed | 69.89% | ablation_training | mesh | 324,394 | 84.32% ± 0.08% | n/a | 0 / 0 / 0 | 2.85 h |

### Seed 2026 (run `39981f9a-3c18-425a-94ac-dd564828fd76`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.09% | 68.80% ± 3.89% | 76.30% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 76.65% | 76.60% ± 0.03% | 75.12% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 74.35% | 73.86% ± 0.06% | 73.85% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.09% | 60.00% | 68.80% | 60.06% | – | – | – |
| ablation_training | ablation_training | 76.65% | 76.56% | 76.60% | 76.53% | +7.56 | +7.56 | – |
| ablation_training | ablation_training | 74.35% | 74.28% | 73.86% | 73.76% | -2.31 | +5.26 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it achieves higher accuracy despite sending more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve accuracy by at least 0.005 given that the current best configuration already outperforms all previous attempts and the remaining parameter space has been exhausted.

Model left on every worker: ablation_training (worker3), global val 76.72%, test 76.62%, installed.

### Seed 17 (run `49fbe239-4f30-4e5f-8a54-0b3847dad24f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.06% | 69.89% ± 3.98% | 78.52% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs8 | 130,570 | 75.44% | 75.14% ± 0.03% | 76.97% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 74.58% | 74.10% ± 0.02% | 75.44% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.06% | 62.58% | 69.89% | 62.20% | – | – | – |
| ablation_training | ablation_training | 75.44% | 75.30% | 75.14% | 75.11% | +5.38 | +5.38 | – |
| ablation_training | ablation_training | 74.58% | 74.50% | 74.10% | 74.07% | -0.86 | +4.52 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology to see if it achieves higher accuracy despite sending more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the current best configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the current best result of 0.7544 and the negative impact of changing lr_factor or model size.

Model left on every worker: ablation_training (worker3), global val 75.52%, test 75.11%, installed.

### Seed 42 (run `421a2977-00f5-4eeb-9027-7e7a96c0ceed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.89% | 69.89% ± 4.17% | 82.28% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs8 | 130,570 | 76.67% | 76.76% ± 0.07% | 75.50% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 85.08% | 84.32% ± 0.08% | 84.22% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.89% | 62.96% | 69.89% | 61.30% | – | – | – |
| ablation_training | ablation_training | 76.67% | 76.60% | 76.76% | 76.63% | +5.78 | +5.78 | – |
| ablation_training | ablation_training | 85.08% | 84.80% | 84.32% | 84.19% | +8.42 | +14.20 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with higher learning rate to see if it outperforms the baseline despite sending more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the small model on the mesh topology with standard learning rate to see if it matches the large model's accuracy while sending significantly less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.8508.

Model left on every worker: ablation_training (worker5), global val 85.28%, test 84.23%, installed.
