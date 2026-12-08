# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-08 15:50 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 79.17% ± 1.77 |
| Best model test accuracy | 88.20% ± 0.52 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.20% ± 0.52 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 80.25% | ablation_training | mesh | 28,810 | 88.67% ± 0.00% | n/a | 0 / 0 / 0 | 0.44 h |
| 17 | completed | 80.58% | ablation_training | mesh | 28,810 | 88.45% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 42 | completed | 76.67% | ablation_training | mesh | 28,810 | 87.47% ± 0.00% | n/a | 0 / 0 / 0 | 0.34 h |

### Seed 2026 (run `3113d417-d6fc-4052-ad6b-13324da6fc5f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 80.34% | 80.25% ± 2.68% | 87.00% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 87.97% | 88.18% ± 0.00% | 88.57% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 89.20% | 88.67% ± 0.00% | 89.03% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 89.12% | 88.87% ± 0.00% | 89.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 80.34% | 76.07% | 80.25% | 76.39% | – | – | – |
| ablation_training | ablation_training | 87.97% | 87.97% | 88.18% | 88.18% | +7.62 | +7.62 | – |
| ablation_training | ablation_training | 89.20% | 89.20% | 88.67% | 88.67% | +1.23 | +8.86 | – |
| ablation_training | ablation_training | 89.12% | 89.12% | 88.87% | 88.87% | -0.08 | +8.77 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's 'mesh' recommendation is selected as it offers the fastest convergence rate for non-IID data (Dirichlet alpha=0.05), which is critical to prevent local minima traps; this overrides the
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent recommendation (Rule 1), supported by Trial 1's superior accuracy (0.8797 vs baseline 0.8034) and high confidence (0.95). Resources: Adopted ResourceAgent's syn
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent and AggregationAgent both strongly recommend 'mesh' and 'trimmed_mean' respectively, citing Trial 2's superior performance (0.8920) over the baseline and Trial 1. The ResourceAgent propo
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 89.20%, test 88.67%, installed.

### Seed 17 (run `2841559e-239d-4db8-b4ca-4fa1d1ef4375`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.56% | 80.58% ± 3.14% | 83.01% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 88.82% | 88.30% ± 0.00% | 88.50% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 89.00% | 87.96% ± 0.00% | 89.02% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 89.18% | 88.45% ± 0.00% | 89.36% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.56% | 74.45% | 80.58% | 73.26% | – | – | – |
| ablation_training | ablation_training | 88.82% | 88.82% | 88.30% | 88.30% | +7.25 | +7.25 | – |
| ablation_training | ablation_training | 89.00% | 89.00% | 87.96% | 87.96% | +0.18 | +7.44 | – |
| ablation_training | ablation_training | 89.18% | 89.18% | 88.45% | 88.45% | +0.18 | +7.62 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology because the TopologyAgent identified significant non-IID variance (Dirichlet alpha=0.05) causing bottlenecks in Directed Ring; Mesh provides faster gradient mixing critical for avoi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' per TopologyAgent (Rule 1) as it is the highest-confidence recommendation with a positive expected accuracy delta (+0.045), superseding the safe default due to the primary objective
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the owner of this dimension and its recommendation aligns with the highest performing trial (Trial 2). Resources: Adopted sync_mode='sync', lr_factor=1
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 89.18%, test 88.45%, installed.

### Seed 42 (run `0061ff4e-7762-43e8-a726-2569cb70482e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 76.85% | 76.67% ± 4.47% | 87.92% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 87.75% | 87.47% ± 0.00% | 88.43% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 86.10% | 86.03% ± 0.00% | 87.10% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 85.60% | 85.09% ± 0.00% | 86.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 76.85% | 68.00% | 76.67% | 66.87% | – | – | – |
| ablation_training | ablation_training | 87.75% | 87.75% | 87.47% | 87.47% | +10.90 | +10.90 | – |
| ablation_training | ablation_training | 86.10% | 86.10% | 86.03% | 86.03% | -1.65 | +9.25 | – |
| ablation_training | ablation_training | 85.60% | 85.60% | 85.09% | 85.09% | -0.50 | +8.75 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected mesh topology per TopologyAgent (confidence 0.85, delta +0.032) to mitigate non-IID Dirichlet(0.5) bottlenecks in directed_ring. Selected trimmed_mean per AggregationAgent (confidence 0.65, delta
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on a +0.109 accuracy delta observed in Trial 1 versus the baseline directed_ring, prioritizing information mixing for non-IID data. The AggregationAgent strongly 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the proven optimal configuration (0.8775 accuracy) for this non-IID dataset; switching to other topologies carries no positive delta and risks performa
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 87.75%, test 87.47%, installed.
