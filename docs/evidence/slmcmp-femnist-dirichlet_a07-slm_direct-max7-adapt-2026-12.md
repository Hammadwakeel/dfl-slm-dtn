# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-14 18:51 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | slm_direct |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.94% ± 0.58 |
| Best model test accuracy | 83.07% ± 0.44 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.07% ± 0.45 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 72.39% | ablation_training | mesh | 133,150 | 83.00% ± 0.02% | n/a | 0 / 0 / 0 | 0.33 h |
| 17 | completed | 72.68% | ablation_training | mesh | 133,150 | 83.64% ± 0.01% | n/a | 0 / 0 / 0 | 0.34 h |
| 42 | completed | 73.75% | ablation_training | mesh | 35,518 | 82.57% ± 0.02% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `43d97786-ef06-4871-ba68-cc977638f345`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.25% | 72.39% ± 1.23% | 78.94% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 83.90% | 83.00% ± 0.02% | 83.41% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 81.56% | 80.96% ± 0.03% | 81.02% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.25% | 71.38% | 72.39% | 70.55% | – | – | – |
| ablation_training | ablation_training | 83.90% | 83.88% | 83.00% | 82.97% | +10.65 | +10.65 | – |
| ablation_training | ablation_training | 81.56% | 81.51% | 80.96% | 80.91% | -2.34 | +8.31 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the mesh topology with a larger batch size to see if it can match or exceed the baseline accuracy while sending significantly more data.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the small model on the mesh topology to see if it can match the large model's accuracy while sending significantly less data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. No further configuration changes are likely to improve validation accuracy by at least 0.005 given the current best result of 0.8390.

Model left on every worker: ablation_training (worker7), global val 83.93%, test 83.01%, installed.

### Seed 17 (run `2c12434f-7fb8-4e63-b0e7-8462bac4a653`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.98% | 72.68% ± 3.88% | 79.55% |
| ablation_training | completed | mesh | large-cnn3-lr1x-bs64 | 133,150 | 84.07% | 83.64% ± 0.01% | 83.59% |
| ablation_training | completed | mesh | large-cnn3-lr3x-bs64 | 133,150 | 83.65% | 83.37% ± 0.00% | 83.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.98% | 66.23% | 72.68% | 65.35% | – | – | – |
| ablation_training | ablation_training | 84.07% | 84.03% | 83.64% | 83.62% | +11.10 | +11.10 | – |
| ablation_training | ablation_training | 83.65% | 83.61% | 83.37% | 83.37% | -0.42 | +10.67 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the large model on the most accurate mesh topology with a larger batch size to see if it can beat the baseline accuracy.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing a higher learning rate on the best-performing configuration to see if it can further improve accuracy without exceeding the 0.005 threshold.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. All remaining configurations are either more expensive or have already been tested with worse results, and no change is likely to exceed the current best accuracy of 0.8407 by at least 0.005.

Model left on every worker: ablation_training (worker4), global val 84.10%, test 83.65%, installed.

Errors recorded during the run:

- initial_model failed: Could not reach worker7 to check training status: <urlopen error timed out>

### Seed 42 (run `9c9fc9e4-c44f-4d14-ac92-2871ab25f2f0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 74.04% | 73.75% ± 1.39% | 77.34% |
| ablation_training | completed | directed_ring | baseline-lr1x-bs32 | 35,518 | 74.62% | 74.21% ± 1.42% | 78.87% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 82.46% | 82.57% ± 0.02% | 82.49% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 74.04% | 72.16% | 73.75% | 71.34% | – | – | – |
| ablation_training | ablation_training | 74.62% | 73.01% | 74.21% | 72.14% | +0.58 | +0.58 | – |
| ablation_training | ablation_training | 82.46% | 82.40% | 82.57% | 82.54% | +7.84 | +8.42 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM unavailable: the baseline's configuration.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Testing the mesh topology on the small model to see if it can beat the current best accuracy of 0.7462 despite sending more data.
1. finish_workflow chosen by policy_slm_direct: SLM Agent: finish. Further trials are unlikely to improve validation accuracy by at least 0.005 given the strong performance of the mesh topology and the strict tolerance for equivalent results.

Model left on every worker: ablation_training (worker5), global val 82.50%, test 82.55%, installed.
