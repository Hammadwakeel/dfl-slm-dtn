# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-17 16:27 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct_notwin |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.25% ± 0.70 |
| Best model test accuracy | 82.51% ± 0.42 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.49% ± 0.43 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.27% | ablation_training | mesh | 133,150 | 81.94% ± 0.02% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 69.89% | ablation_training | mesh | 133,150 | 82.69% ± 0.01% | n/a | 0 / 0 / 0 | 0.42 h |
| 42 | completed | 69.58% | ablation_training | mesh | 133,150 | 82.91% ± 0.02% | n/a | 0 / 0 / 0 | 0.43 h |

### Seed 2026 (run `42934e08-4a69-47e0-8292-68a66c831538`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.55% | 68.27% ± 2.67% | 76.12% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.19% | 81.94% ± 0.02% | 82.12% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 79.32% | 78.32% ± 0.04% | 78.41% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs32 | 133,150 | 81.33% | 80.40% ± 0.82% | 82.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.55% | 63.78% | 68.27% | 63.23% | – | – | – |
| ablation_training | ablation_training | 83.19% | 83.15% | 81.94% | 81.91% | +14.64 | +14.64 | – |
| ablation_training | ablation_training | 79.32% | 79.25% | 78.32% | 78.24% | -3.87 | +10.77 | – |
| ablation_training | ablation_training | 81.33% | 80.00% | 80.40% | 79.17% | +2.01 | +12.78 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and full batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model baseline within the accuracy threshold.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with a large model to balance its superior mixing speed against lower data transfer costs compared to the mesh.
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker7), global val 83.23%, test 81.91%, installed.

### Seed 17 (run `64c728f0-80b3-4032-ba26-fe0f52fea2d5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.76% | 69.89% ± 3.06% | 75.58% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 82.73% | 82.69% ± 0.01% | 82.50% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.62% | 81.24% ± 0.02% | 80.65% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 133,150 | 80.75% | 80.60% ± 0.97% | 83.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.76% | 65.03% | 69.89% | 65.70% | – | – | – |
| ablation_training | ablation_training | 82.73% | 82.70% | 82.69% | 82.67% | +12.97 | +12.97 | – |
| ablation_training | ablation_training | 81.62% | 81.58% | 81.24% | 81.22% | -1.11 | +11.86 | – |
| ablation_training | ablation_training | 80.75% | 79.65% | 80.60% | 79.37% | -0.87 | +10.99 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and full batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model's baseline while keeping data transfer low.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh's accuracy while transmitting significantly less data.
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker7), global val 82.76%, test 82.67%, installed.

### Seed 42 (run `6d9d3bf7-3b62-4000-9f16-aa7fda97c41a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.65% | 69.58% ± 4.73% | 78.63% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.11% | 82.91% ± 0.02% | 82.80% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.57% | 81.60% ± 0.03% | 80.35% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 133,150 | 81.03% | 80.51% ± 0.69% | 82.97% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.65% | 58.13% | 69.58% | 58.41% | – | – | – |
| ablation_training | ablation_training | 83.11% | 83.06% | 82.91% | 82.88% | +13.46 | +13.46 | – |
| ablation_training | ablation_training | 81.57% | 81.51% | 81.60% | 81.55% | -1.54 | +11.92 | – |
| ablation_training | ablation_training | 81.03% | 79.81% | 80.51% | 79.36% | -0.54 | +11.37 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and full batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it can beat the large model's baseline without incurring its high communication cost.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh accuracy while transmitting significantly less data (48MB vs 112MB).
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker4), global val 83.15%, test 82.91%, installed.
