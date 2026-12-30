# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-30 00:13 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 46.54% ± 3.24 |
| Best model test accuracy | 74.74% ± 0.07 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 74.74% ± 0.07 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 48.57% | ablation_training | mesh | 33,643 | 74.78% ± 0.00% | n/a | 0 / 0 / 0 | 0.56 h |
| 17 | completed | 49.07% | ablation_training | mesh | 33,643 | 74.81% ± 0.00% | n/a | 0 / 0 / 0 | 0.55 h |
| 42 | completed | 41.97% | ablation_training | mesh | 33,643 | 74.64% ± 0.00% | n/a | 0 / 0 / 0 | 0.53 h |

### Seed 2026 (run `29723fc3-45cd-4aaa-a818-70ecdebf00d5`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 50.87% | 48.57% ± 8.04% | 55.37% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 79.88% | 75.44% ± 0.00% | 76.99% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 79.04% | 74.77% ± 0.00% | 76.09% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 80.57% | 74.78% ± 0.00% | 77.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 50.87% | 35.55% | 48.57% | 33.76% | – | – | – |
| ablation_training | ablation_training | 79.88% | 79.88% | 75.44% | 75.44% | +29.01 | +29.01 | – |
| ablation_training | ablation_training | 79.04% | 79.04% | 74.77% | 74.77% | -0.84 | +28.17 | – |
| ablation_training | ablation_training | 80.57% | 80.57% | 74.78% | 74.78% | +1.53 | +29.70 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): For the GTSRB non-IID (Dirichlet_a01) task with 8 Jetson workers, the TopologyAgent's 'mesh' recommendation is selected over the baseline 'directed_ring' because mesh provides superior information mixing 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.001), which aligns with the proven success of Trial 1 where mesh outperformed directed_ring by ~2
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical superiority over directed_ring for non-IID GTSRB data, with a high confidence (0.85) and positive expected delta. The AggregationAgent strongly favo
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 80.57%, test 74.78%, installed.

### Seed 17 (run `6da4f21c-0b06-45bd-afdf-6c4b872179a1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 51.43% | 49.07% ± 2.98% | 66.01% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 77.76% | 74.81% ± 0.00% | 80.46% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 77.68% | 74.74% ± 0.00% | 80.03% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 77.23% | 73.80% ± 0.00% | 79.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.43% | 46.49% | 49.07% | 44.25% | – | – | – |
| ablation_training | ablation_training | 77.76% | 77.76% | 74.81% | 74.81% | +26.33 | +26.33 | – |
| ablation_training | ablation_training | 77.68% | 77.68% | 74.74% | 74.74% | -0.08 | +26.25 | – |
| ablation_training | ablation_training | 77.23% | 77.23% | 73.80% | 73.80% | -0.46 | +25.79 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's 'mesh' recommendation is selected over the baseline 'directed_ring' due to high confidence (0.85) and a significant expected accuracy delta (+0.042), which is critical for mitigating p
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' as the safe default and aligns with historical data showing superior performance over directed_ring. The AggregationAgent strongly supports 'trimmed_mean' based on cons
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 77.76%, test 74.81%, installed.

### Seed 42 (run `ecd2fde0-5628-4eb1-aed5-94a0fb1da1bb`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 43.72% | 41.97% ± 7.76% | 61.82% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 78.70% | 73.75% ± 0.00% | 79.98% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 78.65% | 75.69% ± 0.00% | 80.40% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 79.75% | 74.64% ± 0.00% | 80.54% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 43.72% | 30.96% | 41.97% | 27.93% | – | – | – |
| ablation_training | ablation_training | 78.70% | 78.70% | 73.75% | 73.75% | +34.98 | +34.98 | – |
| ablation_training | ablation_training | 78.65% | 78.65% | 75.69% | 75.69% | -0.05 | +34.93 | – |
| ablation_training | ablation_training | 79.75% | 79.75% | 74.64% | 74.64% | +1.10 | +36.03 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent as the baseline directed_ring showed severe stagnation (0.4372) due to non-IID heterogeneity; mesh offers fastest information mixing critical for Dirichlet(a=0.1
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the massive accuracy delta (0.4372 -> 0.7870) observed in Trial 1 compared to the baseline directed_ring topology; this is the dominant factor for non-IID GTSR
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical superiority over 'directed_ring' (0.7870 vs 0.4372), which aligns with the secondary objective of efficiency by enabling parallel updates without sa
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 79.75%, test 74.64%, installed.
