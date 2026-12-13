# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-12 23:03 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.12% ± 0.85 |
| Best model test accuracy | 83.27% ± 0.56 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 83.27% ± 0.56 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.82% | ablation_training | mesh | 324,394 | 82.86% ± 0.00% | n/a | 0 / 0 / 0 | 2.84 h |
| 17 | completed | 68.26% | ablation_training | mesh | 324,394 | 82.90% ± 0.00% | n/a | 0 / 0 / 0 | 3.81 h |
| 42 | completed | 70.28% | ablation_training | mesh | 324,394 | 84.06% ± 0.00% | n/a | 0 / 0 / 0 | 4.11 h |

### Seed 2026 (run `15f2a60a-104e-408b-97c4-56e3c5ea359f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.10% | 68.82% ± 3.81% | 76.25% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.38% | 82.86% ± 0.00% | 82.74% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 324,394 | 80.32% | 79.90% ± 0.00% | 79.64% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 324,394 | 82.88% | 82.18% ± 0.00% | 81.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.10% | 61.38% | 68.82% | 61.20% | – | – | – |
| ablation_training | ablation_training | 83.38% | 83.38% | 82.86% | 82.86% | +14.28 | +14.28 | – |
| ablation_training | ablation_training | 80.32% | 80.32% | 79.90% | 79.90% | -3.06 | +11.22 | – |
| ablation_training | ablation_training | 82.88% | 82.88% | 82.18% | 82.18% | +2.56 | +13.78 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 83.38%, test 82.86%, installed.

### Seed 17 (run `13f25687-5498-437c-b31a-1f6281977303`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.60% | 68.26% ± 5.21% | 76.89% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.88% | 83.41% ± 0.00% | 84.75% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 324,394 | 84.26% | 82.90% ± 0.00% | 84.61% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 324,394 | 80.64% | 79.94% ± 0.00% | 81.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.60% | 59.62% | 68.26% | 60.03% | – | – | – |
| ablation_training | ablation_training | 83.88% | 83.88% | 83.41% | 83.41% | +15.28 | +15.28 | – |
| ablation_training | ablation_training | 84.26% | 84.26% | 82.90% | 82.90% | +0.38 | +15.66 | – |
| ablation_training | ablation_training | 80.64% | 80.64% | 79.94% | 79.94% | -3.62 | +12.04 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 84.26%, test 82.90%, installed.

### Seed 42 (run `d3184c40-7172-4984-96cd-85a93091cb0a`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.93% | 70.28% ± 3.77% | 82.69% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.86% | 84.06% ± 0.00% | 84.04% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 324,394 | 82.08% | 81.90% ± 0.00% | 81.11% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs8 | 324,394 | 83.24% | 83.59% ± 0.00% | 83.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.93% | 63.44% | 70.28% | 61.90% | – | – | – |
| ablation_training | ablation_training | 83.86% | 83.86% | 84.06% | 84.06% | +12.93 | +12.93 | – |
| ablation_training | ablation_training | 82.08% | 82.08% | 81.90% | 81.90% | -1.78 | +11.15 | – |
| ablation_training | ablation_training | 83.24% | 83.24% | 83.59% | 83.59% | +1.16 | +12.31 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 8.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 8.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 83.86%, test 84.06%, installed.
