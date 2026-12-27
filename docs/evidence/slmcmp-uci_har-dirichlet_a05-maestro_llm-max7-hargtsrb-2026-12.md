# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-27 20:07 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | uci_har |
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
| Baseline test accuracy | 86.97% ± 1.32 |
| Best model test accuracy | 91.38% ± 0.28 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 91.38% ± 0.28 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 85.74% | ablation_training | mesh | 28,294 | 91.01% ± 0.00% | n/a | 0 / 0 / 0 | 0.20 h |
| 17 | completed | 86.37% | ablation_training | mesh | 28,294 | 91.45% ± 0.00% | n/a | 0 / 0 / 0 | 0.22 h |
| 42 | completed | 88.81% | ablation_training | mesh | 28,294 | 91.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.24 h |

### Seed 2026 (run `0df52579-d426-46fd-b66b-9a9a1a9925d6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 89.57% | 85.74% ± 6.44% | 93.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 94.43% | 91.01% ± 0.00% | 94.90% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 94.16% | 90.74% ± 0.00% | 94.88% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 93.75% | 90.97% ± 0.00% | 94.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 89.57% | 75.14% | 85.74% | 71.26% | – | – | – |
| ablation_training | ablation_training | 94.43% | 94.43% | 91.01% | 91.01% | +4.86 | +4.86 | – |
| ablation_training | ablation_training | 94.16% | 94.16% | 90.74% | 90.74% | -0.27 | +4.59 | – |
| ablation_training | ablation_training | 93.75% | 93.75% | 90.97% | 90.97% | -0.41 | +4.18 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent rule as it offers the fastest convergence for non-IID data (Dirichlet alpha=0.05), with sufficient memory headroom on Jetson devices to handle N^2 communication co
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 1's superior performance over the baseline directed_ring, with a high confidence (0.9) and positive expected accuracy delta (0.015). The AggregationAgent
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical performance where it outperformed the baseline directed_ring by ~5%, and this recommendation is reinforced by Trial 1's peak accuracy (0.9443). The 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 94.43%, test 91.01%, installed.

### Seed 17 (run `29d98291-0490-46cd-a4fb-5930b7c4b324`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.86% | 86.37% ± 3.56% | 94.38% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.79% | 91.45% ± 0.00% | 95.39% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.52% | 93.42% ± 0.00% | 95.02% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.79% | 91.25% ± 0.00% | 95.32% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.86% | 80.71% | 86.37% | 79.47% | – | – | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 91.45% | 91.45% | +3.92 | +3.92 | – |
| ablation_training | ablation_training | 95.52% | 95.52% | 93.42% | 93.42% | -0.27 | +3.65 | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 91.25% | 91.25% | +0.27 | +3.92 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.75, Delta +0.018) over baseline 'directed_ring' to accelerate information mixing in non-IID Dirichlet(a=0.05) settings, as mesh provides better gradient
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on Trial 2 of 3 for uci_har with non-IID Dirichlet_a05 data on 8 Jetsons: The TopologyAgent recommends 'mesh' as it directly replicates the high-accuracy configuration from Trial 1 (0.9579 vs baseli
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.92) and a positive expected accuracy delta (+0.0393), which aligns with the historical data showing 'directed_ring' underperformance. The Aggreg
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 95.79%, test 91.45%, installed.

### Seed 42 (run `86070584-f811-47e6-96db-9c10b7828767`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 91.90% | 88.81% ± 2.75% | 96.32% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 93.31% | 90.69% ± 0.21% | 92.59% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.11% | 91.69% ± 0.00% | 93.88% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.11% | 91.79% ± 0.00% | 93.37% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.90% | 85.73% | 88.81% | 82.12% | – | – | – |
| ablation_training | ablation_training | 93.31% | 93.07% | 90.69% | 90.13% | +1.41 | +1.41 | – |
| ablation_training | ablation_training | 95.11% | 95.11% | 91.69% | 91.69% | +1.80 | +3.21 | – |
| ablation_training | ablation_training | 95.11% | 95.11% | 91.79% | 91.79% | +0.00 | +3.21 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' over the baseline's 'directed_ring' due to non-IID data (Dirichlet 0.5) requiring faster information propagation to prevent divergence, with a high confidence (0.85) an
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent and AggregationAgent both recommend 'mesh' and 'trimmed_mean' respectively, citing the superior performance (0.9331) observed in Trial 1 compared to the baseline. The ResourceAgent propo
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance (0.9511) over the baseline directed_ring and Trial 1's async variant, citing its effectiveness for non-IID Dirichlet_a05 data wi
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 95.11%, test 91.69%, installed.
