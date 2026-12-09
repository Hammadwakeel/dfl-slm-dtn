# Agentic end-to-end supervisor runs: FEMNIST, 1 seed

Generated 2026-12-09 21:57 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.90% |
| Best model test accuracy | 82.28% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 82.31% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 17 | completed | 69.90% | ablation_training | mesh | 35,518 | 82.28% ± 0.04% | n/a | 0 / 0 / 0 | 0.46 h |

### Seed 17 (run `feaa338b-d96c-4967-9114-4e87578143d6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.94% | 69.90% ± 2.68% | 76.09% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.15% | 81.08% ± 0.02% | 79.84% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 35,518 | 78.25% | 78.74% ± 0.02% | 77.96% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 35,518 | 81.94% | 82.28% ± 0.04% | 81.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.94% | 66.88% | 69.90% | 67.03% | – | – | – |
| ablation_training | ablation_training | 81.15% | 81.05% | 81.08% | 81.05% | +11.21 | +11.21 | – |
| ablation_training | ablation_training | 78.25% | 78.20% | 78.74% | 78.71% | -2.90 | +8.31 | – |
| ablation_training | ablation_training | 81.94% | 81.88% | 82.28% | 82.23% | +3.68 | +12.00 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker2), global val 81.96%, test 82.31%, installed.
