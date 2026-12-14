# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-14 14:59 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 78.97% ± 1.70 |
| Best model test accuracy | 88.15% ± 0.79 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.15% ± 0.79 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 79.28% | ablation_training | mesh | 28,810 | 87.03% ± 0.00% | n/a | 0 / 0 / 0 | 0.37 h |
| 17 | completed | 76.75% | ablation_training | mesh | 28,810 | 88.74% ± 0.00% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 80.89% | ablation_training | mesh | 28,810 | 88.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.47 h |

### Seed 2026 (run `4f46b9bb-6c69-4b9c-8c98-f92ce96c67c0`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 79.72% | 79.28% ± 2.71% | 86.43% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 85.91% | 85.43% ± 3.00% | 87.22% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 87.17% | 87.03% ± 0.00% | 87.47% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 86.80% | 86.39% ± 3.09% | 88.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 79.72% | 75.30% | 79.28% | 74.80% | – | – | – |
| ablation_training | ablation_training | 85.91% | 80.40% | 85.43% | 79.73% | +6.18 | +6.18 | – |
| ablation_training | ablation_training | 87.17% | 87.17% | 87.03% | 87.03% | +1.26 | +7.44 | – |
| ablation_training | ablation_training | 86.80% | 81.23% | 86.39% | 80.59% | -0.37 | +7.07 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent as it offers the fastest convergence for non-IID Fashion-MNIST data to establish an upper bound in Trial 1, despite higher communication costs. Adopted 'trimmed_
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' as recommended by TopologyAgent; it outperformed the baseline directed_ring and aligns with Trial 1's success in handling non-IID data via rapid mixing.
Aggregation: Adopt 'trimmed_
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent recommendation (confidence 0.95), supported by historical data showing superior accuracy over directed_ring. Aggregation: Selected 'trimmed_mean' per Aggregatio
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 87.17%, test 87.03%, installed.

### Seed 17 (run `c0a22bd2-eae3-4aeb-9798-919c88581e57`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 77.43% | 76.75% ± 6.23% | 80.79% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 89.45% | 88.74% ± 0.00% | 89.90% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 88.60% | 87.70% ± 0.00% | 88.55% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 89.22% | 88.85% ± 0.00% | 89.75% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 77.43% | 64.20% | 76.75% | 64.24% | – | – | – |
| ablation_training | ablation_training | 89.45% | 89.45% | 88.74% | 88.74% | +12.02 | +12.02 | – |
| ablation_training | ablation_training | 88.60% | 88.60% | 87.70% | 87.70% | -0.85 | +11.17 | – |
| ablation_training | ablation_training | 89.22% | 89.22% | 88.85% | 88.85% | +0.62 | +11.79 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent proposes 'mesh' with high confidence (0.85) and a positive expected accuracy delta (+0.018). Per Rule 1, this overrides the baseline's 'directed_ring'. Aggregation: The Aggrega
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the historical data from Trial 1, the mesh topology with trimmed_mean aggregation achieved a validation accuracy of 0.8945, significantly outperforming the baseline (0.7743). The TopologyAgent an
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical performance where it outperformed the baseline and other topologies; since Trial 1 (mesh) achieved the highest accuracy (0.8945), switching to 'star
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 89.45%, test 88.74%, installed.

### Seed 42 (run `3d797cc9-17e8-4d24-a1ba-2eee182e28a3`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 81.17% | 80.89% ± 2.85% | 84.88% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 88.60% | 88.00% ± 0.00% | 89.20% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 88.70% | 87.67% ± 0.00% | 88.89% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 88.83% | 88.69% ± 0.00% | 89.61% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 81.17% | 75.73% | 80.89% | 75.11% | – | – | – |
| ablation_training | ablation_training | 88.60% | 88.60% | 88.00% | 88.00% | +7.43 | +7.43 | – |
| ablation_training | ablation_training | 88.70% | 88.70% | 87.67% | 87.67% | +0.10 | +7.53 | – |
| ablation_training | ablation_training | 88.83% | 88.83% | 88.69% | 88.69% | +0.13 | +7.66 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent (Rule 1) as it offers the fastest information mixing critical for non-IID Fashion-MNIST within the 10-round constraint, despite higher communication cost compar
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected delta (+0.012). Since Trial 1 successfully demonstrated that mesh topology outperforms directed_ring for t
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.001), which aligns with the historical trend where mesh outperformed directed_ring in non-IID set
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 88.83%, test 88.69%, installed.
