# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-14 10:25 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | topo_complete |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.80% ± 1.54 |
| Best model test accuracy | 98.71% ± 0.19 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.71% ± 0.19 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.44% | ablation_training | mesh | 32,794 | 98.93% ± 0.00% | n/a | 0 / 0 / 0 | 0.32 h |
| 17 | completed | 92.67% | ablation_training | mesh | 32,794 | 98.74% ± 0.00% | n/a | 0 / 0 / 0 | 0.33 h |
| 42 | completed | 96.28% | ablation_training | mesh | 32,794 | 98.47% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `8234dbba-a583-4d37-8f03-27338d72cf9b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.03% | 95.44% ± 3.25% | 95.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.60% | 98.93% ± 0.00% | 98.92% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.70% | 98.93% ± 0.00% | 98.97% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.70% | 97.99% ± 0.00% | 97.95% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.03% | 89.06% | 95.44% | 89.20% | – | – | – |
| ablation_training | ablation_training | 98.60% | 98.60% | 98.93% | 98.93% | +3.57 | +3.57 | – |
| ablation_training | ablation_training | 98.70% | 98.70% | 98.93% | 98.93% | +0.10 | +3.67 | – |
| ablation_training | ablation_training | 97.70% | 97.70% | 97.99% | 97.99% | -1.00 | +2.67 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x0.3, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.70%, test 98.93%, installed.

### Seed 17 (run `ce9fa596-09e5-4d0a-a69f-03de43432626`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.56% | 92.67% ± 4.66% | 96.82% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.68% | 98.74% ± 0.00% | 98.68% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs32 | 32,794 | 98.07% | 98.34% ± 0.00% | 98.22% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.63% | 98.70% ± 0.00% | 98.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.56% | 86.65% | 92.67% | 86.89% | – | – | – |
| ablation_training | ablation_training | 98.68% | 98.68% | 98.74% | 98.74% | +6.12 | +6.12 | – |
| ablation_training | ablation_training | 98.07% | 98.07% | 98.34% | 98.34% | -0.62 | +5.50 | – |
| ablation_training | ablation_training | 98.63% | 98.63% | 98.70% | 98.70% | +0.57 | +6.07 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 32.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x1, batch 64.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.68%, test 98.74%, installed.

### Seed 42 (run `442cd89e-9721-4274-ba4a-51552aad6a79`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.05% | 96.28% ± 1.07% | 96.78% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.63% | 98.47% ± 0.00% | 98.41% |
| ablation_training | completed | mesh | baseline-lr0.3x-bs64 | 32,794 | 97.72% | 97.79% ± 0.00% | 97.61% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 32,794 | 98.57% | 98.75% ± 0.00% | 98.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.05% | 93.07% | 96.28% | 93.96% | – | – | – |
| ablation_training | ablation_training | 98.63% | 98.63% | 98.47% | 98.47% | +2.58 | +2.58 | – |
| ablation_training | ablation_training | 97.72% | 97.72% | 97.79% | 97.79% | -0.92 | +1.66 | – |
| ablation_training | ablation_training | 98.57% | 98.57% | 98.75% | 98.75% | +0.85 | +2.52 | – |

Agent decisions:

1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 1: the method's own configuration.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 2: TPE, structure fixed: lr x0.3, batch 64.
1. ablation_training chosen by policy_topo_complete: Fixed literature topology (Koloskova et al. 2020; Kong et al. 2021: complete graph, uniform mixing): mesh, uniform weights, sync. Trial 3: TPE, structure fixed: lr x3, batch 32.
1. finish_workflow chosen by policy_topo_complete: 3 of 3 configurations trained (topo_complete).

Model left on every worker: ablation_training (worker1), global val 98.63%, test 98.47%, installed.
