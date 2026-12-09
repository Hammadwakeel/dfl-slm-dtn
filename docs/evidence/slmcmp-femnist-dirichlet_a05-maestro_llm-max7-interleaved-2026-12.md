# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-09 06:41 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.41% ± 0.96 |
| Best model test accuracy | 80.66% ± 0.80 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.08% ± 0.54 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.30% | ablation_training | mesh | 35,518 | 79.53% ± 0.50% | n/a | 0 / 0 / 0 | 0.56 h |
| 17 | completed | 70.64% | ablation_training | mesh | 35,518 | 81.11% ± 0.22% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 69.29% | ablation_training | mesh | 35,518 | 81.34% ± 0.00% | n/a | 0 / 0 / 0 | 0.55 h |

### Seed 2026 (run `019c97d7-f749-4e5a-a9b5-ca21bb6042c6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 68.65% | 68.30% ± 2.09% | 76.43% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 80.22% | 79.53% ± 0.50% | 79.87% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 79.96% | 78.80% ± 0.00% | 79.34% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 79.89% | 79.55% ± 0.13% | 79.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.65% | 64.23% | 68.30% | 64.19% | – | – | – |
| ablation_training | ablation_training | 80.22% | 79.80% | 79.53% | 78.93% | +11.56 | +11.56 | – |
| ablation_training | ablation_training | 79.96% | 79.96% | 78.80% | 78.80% | -0.25 | +11.31 | – |
| ablation_training | ablation_training | 79.89% | 79.73% | 79.55% | 79.39% | -0.08 | +11.23 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent rule (safe default when specialists disagree? No, here the specialist proposed mesh with high confidence and positive delta, but Rule 1 says 'star is safe default 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' with high confidence (0.92) and a positive expected accuracy delta (+0.015), citing the proven superiority of mesh over directed_ring in non-IID Dirichlet(0.5
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance over the baseline and Trial 1, prioritizing accuracy. The AggregationAgent selects 'trimmed_mean' as it consistently outperforme
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker5), global val 80.83%, test 80.33%, installed.

### Seed 17 (run `2526651f-1c2b-419f-aab3-d798fc791fe8`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.70% | 70.64% ± 2.32% | 76.50% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.54% | 81.11% ± 0.22% | 81.20% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.06% | 81.33% ± 0.00% | 80.78% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.19% | 81.26% ± 0.16% | 81.12% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.70% | 66.46% | 70.64% | 66.79% | – | – | – |
| ablation_training | ablation_training | 81.54% | 81.13% | 81.11% | 80.87% | +10.84 | +10.84 | – |
| ablation_training | ablation_training | 81.06% | 81.06% | 81.33% | 81.33% | -0.48 | +10.36 | – |
| ablation_training | ablation_training | 81.19% | 80.95% | 81.26% | 81.14% | +0.12 | +10.48 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent recommendation (confidence 0.85, delta +0.042) to maximize information mixing for non-IID Dirichlet(0.5) data on Jetson hardware. Adopted Trimmed Mean aggregation 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance over the baseline and Trial 1, citing full connectivity benefits for non-IID data. The AggregationAgent strongly supports 'trimm
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker5), global val 81.93%, test 81.59%, installed.

### Seed 42 (run `183b4589-368d-4108-8b9e-c6022131a28f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.59% | 69.29% ± 4.66% | 78.60% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.12% | 81.21% ± 1.34% | 81.23% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.46% | 81.34% ± 0.00% | 80.93% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 80.41% | 80.26% ± 0.00% | 79.90% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.59% | 58.16% | 69.29% | 58.14% | – | – | – |
| ablation_training | ablation_training | 81.12% | 77.76% | 81.21% | 77.80% | +11.52 | +11.52 | – |
| ablation_training | ablation_training | 81.46% | 81.46% | 81.34% | 81.34% | +0.35 | +11.87 | – |
| ablation_training | ablation_training | 80.41% | 80.41% | 80.26% | 80.26% | -1.05 | +10.82 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's recommendation ('mesh') is selected because the baseline 'directed_ring' suffers from slow information mixing in non-IID Dirichlet(α=0.5) settings, and the mesh topology offers the fas
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the measured history, Trial 2 achieved the peak validation accuracy of 0.8146 using a mesh topology, trimmed_mean aggregation, semi_sync mode, lr_factor=1.0, and batch_size=32. The TopologyAgent 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 81.46%, test 81.34%, installed.
