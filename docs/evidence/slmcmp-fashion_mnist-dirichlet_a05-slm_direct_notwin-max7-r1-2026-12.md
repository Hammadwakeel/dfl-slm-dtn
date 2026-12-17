# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-17 13:07 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct_notwin |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.22% ± 1.50 |
| Best model test accuracy | 90.22% ± 0.40 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 90.21% ± 0.40 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 78.56% | ablation_training | mesh | 129,770 | 90.48% ± 0.01% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 79.87% | ablation_training | mesh | 129,770 | 90.53% ± 0.01% | n/a | 0 / 0 / 0 | 0.27 h |
| 42 | completed | 76.24% | ablation_training | mesh | 129,770 | 89.66% ± 0.01% | n/a | 0 / 0 / 0 | 0.30 h |

### Seed 2026 (run `c048c1c0-4037-4d31-82cb-2825ec8eeaa7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 78.72% | 78.56% ± 2.63% | 87.20% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 90.66% | 90.48% ± 0.01% | 90.66% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 86.69% | 86.81% ± 0.03% | 86.75% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 88.69% | 88.44% ± 1.41% | 90.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 78.72% | 72.58% | 78.56% | 73.44% | – | – | – |
| ablation_training | ablation_training | 90.66% | 90.58% | 90.48% | 90.45% | +11.94 | +11.94 | – |
| ablation_training | ablation_training | 86.69% | 86.63% | 86.81% | 86.74% | -3.98 | +7.97 | – |
| ablation_training | ablation_training | 88.69% | 86.03% | 88.44% | 85.98% | +2.00 | +9.97 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and a larger batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model's baseline while keeping data transfer low.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh accuracy while sending significantly less data (3/7th of mesh).
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker3), global val 90.72%, test 90.47%, installed.

### Seed 17 (run `a78ef71a-4fef-4b7a-bdcc-e60ab8e76d1a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.96% | 79.87% ± 2.62% | 82.87% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 91.31% | 90.53% ± 0.01% | 91.03% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 85.97% | 85.38% ± 0.03% | 84.93% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 89.34% | 88.67% ± 1.10% | 90.96% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.96% | 76.50% | 79.87% | 75.02% | – | – | – |
| ablation_training | ablation_training | 91.31% | 91.28% | 90.53% | 90.52% | +10.35 | +10.35 | – |
| ablation_training | ablation_training | 85.97% | 85.95% | 85.38% | 85.33% | -5.35 | +5.01 | – |
| ablation_training | ablation_training | 89.34% | 86.68% | 88.67% | 86.11% | +3.38 | +8.38 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the largest model on the most efficient mixing topology using full sync and larger batches to establish a strong baseline for non-IID fashion_mnist data.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model's baseline while keeping data transfer low.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh's accuracy while sending significantly less data (3/7th).
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker5), global val 91.33%, test 90.52%, installed.

### Seed 42 (run `6718aa4f-937b-444f-a476-274f17282d60`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.59% | 76.24% ± 6.96% | 87.98% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 89.38% | 89.66% ± 0.01% | 90.46% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 28,810 | 83.85% | 83.43% ± 0.05% | 84.14% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 88.00% | 87.94% ± 1.00% | 90.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.59% | 61.38% | 76.24% | 60.51% | – | – | – |
| ablation_training | ablation_training | 89.38% | 89.37% | 89.66% | 89.65% | +12.79 | +12.79 | – |
| ablation_training | ablation_training | 83.85% | 83.68% | 83.43% | 83.36% | -5.53 | +7.25 | – |
| ablation_training | ablation_training | 88.00% | 86.52% | 87.94% | 86.47% | +4.15 | +11.41 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology to maximize accuracy potential before testing cheaper or sparser graphs.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model's baseline while keeping data transfer low.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it achieves accuracy within 0.005 of the best trial while sending significantly less data than the mesh.
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker1), global val 89.40%, test 89.65%, installed.
