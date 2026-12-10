# Agentic end-to-end supervisor runs: FEMNIST, 1 seed

Generated 2026-12-10 02:11 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 69.78% |
| Best model test accuracy | 80.83% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.09% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 69.78% | ablation_training | exponential | 133,150 | 80.83% ± 0.94% | n/a | 0 / 0 / 0 | 0.44 h |

### Seed 17 (run `d812f75e-2fed-4f94-a5c0-274ca5f161d7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.97% | 69.78% ± 3.11% | 75.83% |
| ablation_training | completed | exponential | large-cnn3-lr3x-bs64 | 133,150 | 81.03% | 80.83% ± 0.94% | 83.37% |
| ablation_training | completed | exponential | large-cnn3-lr3x-bs64 | 133,150 | 80.52% | 80.58% ± 1.37% | 83.75% |
| ablation_training | completed | exponential | large-cnn3-lr1x-bs64 | 133,150 | 81.00% | 80.73% ± 0.93% | 83.06% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.97% | 64.49% | 69.78% | 64.15% | – | – | – |
| ablation_training | ablation_training | 81.03% | 79.88% | 80.83% | 79.60% | +11.07 | +11.07 | – |
| ablation_training | ablation_training | 80.52% | 78.71% | 80.58% | 78.39% | -0.51 | +10.55 | – |
| ablation_training | ablation_training | 81.00% | 80.01% | 80.73% | 79.51% | +0.49 | +11.04 | – |

Agent decisions:

1. ablation_training chosen by policy_slm_direct: SLM Agent: Switching to the large model and exponential topology with higher learning rate and batch size to maximize accuracy potential before optimizing for data efficiency.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Switching aggregation to trimmed_mean may improve robustness against non-IID data while keeping the high accuracy and low communication cost of the exponential topology.
1. ablation_training chosen by policy_slm_direct: SLM Agent: Trial 2 showed that lowering the learning rate improves accuracy while keeping data volume nearly identical to Trial 1.
1. finish_workflow chosen by policy_slm_direct: 3 of 3 configurations trained (slm_direct).

Model left on every worker: ablation_training (worker2), global val 82.20%, test 82.09%, installed.
