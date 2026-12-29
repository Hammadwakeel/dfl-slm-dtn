# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-29 17:52 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | gtsrb |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 720 |
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 86.11% ± 0.30 |
| Best model test accuracy | 93.42% ± 0.16 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 93.37% ± 0.21 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.96% | ablation_training | mesh | 33,643 | 93.34% ± 0.00% | n/a | 0 / 0 / 0 | 0.74 h |
| 17 | completed | 85.84% | ablation_training | mesh | 33,643 | 93.29% ± 0.17% | n/a | 0 / 0 / 0 | 0.50 h |
| 42 | completed | 86.54% | ablation_training | mesh | 33,643 | 93.64% ± 0.00% | n/a | 0 / 0 / 0 | 0.46 h |

### Seed 2026 (run `9886a3bf-9ff3-48a9-a59f-2f2ecb11aeed`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.51% | 85.96% ± 2.17% | 92.96% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.55% | 92.96% ± 0.00% | 98.33% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.62% | 93.34% ± 0.00% | 98.46% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.37% | 92.79% ± 0.00% | 98.36% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.51% | 87.15% | 85.96% | 83.48% | – | – | – |
| ablation_training | ablation_training | 98.55% | 98.55% | 92.96% | 92.96% | +8.04 | +8.04 | – |
| ablation_training | ablation_training | 98.62% | 98.62% | 93.34% | 93.34% | +0.08 | +8.11 | – |
| ablation_training | ablation_training | 98.37% | 98.37% | 92.79% | 92.79% | -0.25 | +7.86 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent as it offers the highest expected accuracy delta (0.042) for non-IID GTSRB data, outweighing communication costs compared to the baseline ring. Adopted 'trimmed_
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent proposes 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.012), which overrides the ResourceAgent's suggestion to revert to a ring topology for efficiency. T
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical data showing it vastly outperforms the directed_ring baseline (0.9051 vs ~0.986), which aligns with the need for fast mixing in non-IID GTSRB data. 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.62%, test 93.34%, installed.

### Seed 17 (run `314b9872-e2b3-4a91-92cb-41d17fa9765c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 90.87% | 85.84% ± 2.56% | 94.10% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 97.76% | 92.71% ± 0.04% | 97.70% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.83% | 93.20% ± 0.00% | 97.93% |
| ablation_training | completed | mesh | baseline-lr3x-bs32 | 33,643 | 98.16% | 93.29% ± 0.17% | 98.01% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.87% | 87.02% | 85.84% | 82.64% | – | – | – |
| ablation_training | ablation_training | 97.76% | 97.60% | 92.71% | 92.68% | +6.89 | +6.89 | – |
| ablation_training | ablation_training | 97.83% | 97.83% | 93.20% | 93.20% | +0.08 | +6.96 | – |
| ablation_training | ablation_training | 98.16% | 97.86% | 93.29% | 92.88% | +0.33 | +7.29 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent recommendation (confidence 0.95, expected delta +0.012) as it outperformed the baseline directed_ring in Trial 1 and offers superior mixing for non-IID GTSRB da
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical superiority (0.9783 vs 0.9087), which aligns with the AggregationAgent's preference for 'trimmed_mean' to handle non-IID data robustness. The Resour
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker5), global val 98.29%, test 93.14%, installed.

### Seed 42 (run `96d6c01a-c51e-4f8f-be9b-faccbcfa436e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 91.37% | 86.54% ± 1.17% | 95.03% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.68% | 93.14% ± 0.00% | 97.76% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.14% | 93.64% ± 0.00% | 98.35% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.32% | 92.60% ± 0.00% | 97.46% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.37% | 88.50% | 86.54% | 84.92% | – | – | – |
| ablation_training | ablation_training | 97.68% | 97.68% | 93.14% | 93.14% | +6.31 | +6.31 | – |
| ablation_training | ablation_training | 98.14% | 98.14% | 93.64% | 93.64% | +0.46 | +6.77 | – |
| ablation_training | ablation_training | 97.32% | 97.32% | 92.60% | 92.60% | -0.82 | +5.95 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's 'mesh' recommendation is selected because the baseline (directed_ring) suffers from slow information mixing in non-IID GTSRB data; the mesh topology offers the fastest convergence rate
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.0631). Historical data confirms 'mesh' significantly outperforms the baseline 'directed
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' as per TopologyAgent's recommendation and historical evidence showing significant superiority over 'directed_ring'. Aggregation: Select 'trimmed_mean' per AggregationAgent, which co
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.14%, test 93.64%, installed.
