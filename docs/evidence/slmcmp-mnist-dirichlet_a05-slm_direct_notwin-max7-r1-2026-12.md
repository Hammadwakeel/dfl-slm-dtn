# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-17 10:36 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | slm_direct_notwin |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.44% ± 1.43 |
| Best model test accuracy | 99.06% ± 0.12 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 99.06% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.57% | ablation_training | mesh | 129,770 | 99.09% ± 0.00% | n/a | 0 / 0 / 0 | 0.30 h |
| 17 | completed | 92.43% | ablation_training | mesh | 129,770 | 98.90% ± 0.00% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 95.32% | ablation_training | mesh | 129,770 | 99.19% ± 0.01% | n/a | 0 / 0 / 0 | 0.32 h |

### Seed 2026 (run `74d35f5d-2b48-46c7-ace0-98c22c43bd2b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.99% | 95.57% ± 2.02% | 97.13% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.85% | 99.09% ± 0.00% | 98.82% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.49% | 98.85% ± 0.00% | 98.65% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 98.23% | 98.68% ± 0.35% | 98.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.99% | 89.73% | 95.57% | 90.76% | – | – | – |
| ablation_training | ablation_training | 98.85% | 98.85% | 99.09% | 99.09% | +3.86 | +3.86 | – |
| ablation_training | ablation_training | 98.49% | 98.48% | 98.85% | 98.85% | -0.36 | +3.50 | – |
| ablation_training | ablation_training | 98.23% | 97.37% | 98.68% | 97.81% | -0.26 | +3.24 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and full batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the large model's baseline while keeping data transfer low.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh's accuracy while transmitting significantly less data (3/7 of mesh).
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker1), global val 98.85%, test 99.10%, installed.

### Seed 17 (run `56bf1ee1-bdb2-4218-8cd3-affdb5eef568`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.31% | 92.43% ± 3.07% | 97.81% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 98.91% | 98.90% ± 0.00% | 98.78% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.68% | 98.94% ± 0.00% | 98.82% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 98.22% | 98.26% ± 0.34% | 98.76% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.31% | 88.35% | 92.43% | 87.90% | – | – | – |
| ablation_training | ablation_training | 98.91% | 98.90% | 98.90% | 98.90% | +6.61 | +6.61 | – |
| ablation_training | ablation_training | 98.68% | 98.68% | 98.94% | 98.93% | -0.23 | +6.37 | – |
| ablation_training | ablation_training | 98.22% | 97.48% | 98.26% | 97.73% | -0.47 | +5.91 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the densest mesh topology using sync mode and a larger batch size to establish a high-accuracy baseline for non-IID MNIST data.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it outperforms the baseline before considering expensive large models.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh performance while transmitting significantly less data.
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker1), global val 98.92%, test 98.90%, installed.

### Seed 42 (run `eb61de1d-e518-4fc6-9022-bd42b25298f2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.27% | 95.32% ± 2.37% | 96.49% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 129,770 | 99.07% | 99.19% ± 0.01% | 99.01% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.73% | 98.99% ± 0.00% | 98.84% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 129,770 | 98.44% | 98.72% ± 0.14% | 98.77% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.27% | 91.27% | 95.32% | 90.63% | – | – | – |
| ablation_training | ablation_training | 99.07% | 99.07% | 99.19% | 99.18% | +3.79 | +3.79 | – |
| ablation_training | ablation_training | 98.73% | 98.73% | 98.99% | 98.99% | -0.33 | +3.46 | – |
| ablation_training | ablation_training | 98.44% | 98.27% | 98.72% | 98.39% | -0.29 | +3.17 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Start with the large model on the mesh topology using sync mode and full batch size to establish a high-accuracy baseline before testing cheaper or slower configurations.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing a higher learning rate on the small model with mesh topology to see if it can beat the baseline before exploring expensive large models.
1. ablation_training chosen by policy_slm_direct_notwin: SLM Agent: Testing the exponential graph with the large model to see if it matches the mesh performance while transmitting significantly less data.
1. finish_workflow chosen by policy_slm_direct_notwin: 3 of 3 configurations trained (slm_direct_notwin).

Model left on every worker: ablation_training (worker1), global val 99.07%, test 99.19%, installed.
