# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-11 04:07 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 37.99% ± 3.16 |
| Best model test accuracy | 64.42% ± 2.92 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 64.42% ± 2.92 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 40.43% | ablation_training | mesh | 35,518 | 67.01% ± 0.00% | n/a | 0 / 0 / 0 | 0.57 h |
| 17 | completed | 33.54% | ablation_training | mesh | 35,518 | 60.34% ± 0.00% | n/a | 0 / 0 / 0 | 0.66 h |
| 42 | completed | 40.01% | ablation_training | mesh | 35,518 | 65.91% ± 0.00% | n/a | 0 / 0 / 0 | 0.72 h |

### Seed 2026 (run `23d6dede-0908-47a3-9875-a20b104d3667`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.55% | 40.43% ± 2.28% | 57.14% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 56.48% | 56.15% ± 9.84% | 66.31% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 66.96% | 67.01% ± 0.00% | 68.10% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 54.26% | 53.79% ± 8.56% | 64.57% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.55% | 36.67% | 40.43% | 36.42% | – | – | – |
| ablation_training | ablation_training | 56.48% | 38.87% | 56.15% | 39.11% | +15.93 | +15.93 | – |
| ablation_training | ablation_training | 66.96% | 66.96% | 67.01% | 67.01% | +10.48 | +26.41 | – |
| ablation_training | ablation_training | 54.26% | 40.21% | 53.79% | 40.50% | -12.70 | +13.71 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Following the primary objective of maximizing accuracy in Trial 1: 1) Topology: Adopted 'mesh' from TopologyAgent as it offers the fastest gradient mixing for non-IID Dirichlet splits, with a high confide
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' from TopologyAgent as it is the proven high-performance configuration from Trial 1 (0.5648 accuracy) and aligns with the non-IID Dirichlet split requirements for fast information mi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 66.96%, test 67.01%, installed.

### Seed 17 (run `110c7b8d-ae5d-427a-b5ab-8ed87273f3ca`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 33.92% | 33.54% ± 4.42% | 36.67% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 60.99% | 60.34% ± 0.00% | 60.40% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 58.26% | 57.86% ± 0.00% | 59.30% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 59.43% | 59.32% ± 0.00% | 60.10% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 33.92% | 28.67% | 33.54% | 28.22% | – | – | – |
| ablation_training | ablation_training | 60.99% | 60.99% | 60.34% | 60.34% | +27.07 | +27.07 | – |
| ablation_training | ablation_training | 58.26% | 58.26% | 57.86% | 57.86% | -2.73 | +24.34 | – |
| ablation_training | ablation_training | 59.43% | 59.43% | 59.32% | 59.32% | +1.17 | +25.51 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.75, Delta +0.042) over baseline directed_ring to maximize information mixing in non-IID Dirichlet splits, preventing stagnation despite higher communica
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical data showing a massive accuracy jump from the baseline (directed_ring) to Trial 1 (mesh), with an expected delta of +0.012; this is retained as it m
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent (confidence 0.95, delta +0.018), as it historically outperforms directed_ring and chain for this non-IID Dirichlet split. Aggregation: Adopted 'trimmed_mean' pe
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 60.99%, test 60.34%, installed.

### Seed 42 (run `a5065c51-46e0-4693-938e-a7d3ffb069de`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 40.21% | 40.01% ± 5.30% | 57.83% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 50.62% | 50.73% ± 1.59% | 58.25% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 64.51% | 64.50% ± 0.00% | 62.00% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 65.76% | 65.91% ± 0.00% | 63.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 40.21% | 33.56% | 40.01% | 33.26% | – | – | – |
| ablation_training | ablation_training | 50.62% | 48.01% | 50.73% | 47.92% | +10.41 | +10.41 | – |
| ablation_training | ablation_training | 64.51% | 64.51% | 64.50% | 64.50% | +13.89 | +24.30 | – |
| ablation_training | ablation_training | 65.76% | 65.76% | 65.91% | 65.91% | +1.25 | +25.55 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent to break information silos in non-IID Dirichlet splits, as directed_ring caused the low baseline (0.4021). Adopted Trimmed Mean aggregation per AggregationAgent to
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the proven high-performing structure for non-IID Dirichlet splits with 8 workers, offering global gradient mixing superior to directed_ring. Aggregatio
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance over the baseline and Trial 1, citing rapid consensus needs for non-IID data; this is adopted as it aligns with the current best
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 65.76%, test 65.91%, installed.
