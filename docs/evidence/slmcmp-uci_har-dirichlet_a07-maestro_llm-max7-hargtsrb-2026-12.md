# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 16:57 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 88.67% ± 1.93 |
| Best model test accuracy | 92.78% ± 0.48 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.78% ± 0.48 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 89.74% | ablation_training | mesh | 28,294 | 92.37% ± 0.00% | n/a | 0 / 0 / 0 | 0.20 h |
| 17 | completed | 85.96% | ablation_training | mesh | 28,294 | 92.53% ± 0.00% | n/a | 0 / 0 / 0 | 0.21 h |
| 42 | completed | 90.30% | ablation_training | mesh | 28,294 | 93.45% ± 0.00% | n/a | 0 / 0 / 0 | 0.22 h |

### Seed 2026 (run `2c5a7fd5-7700-4d1c-a913-a53ce2f64601`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.72% | 89.74% ± 1.69% | 96.13% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.79% | 91.31% ± 0.00% | 95.04% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 95.92% | 92.37% ± 0.00% | 95.41% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.92% | 91.08% ± 0.00% | 95.25% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.72% | 89.13% | 89.74% | 86.56% | – | – | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 91.31% | 91.31% | +2.07 | +2.07 | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 92.37% | 92.37% | +0.14 | +2.21 | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 91.08% | 91.08% | +0.00 | +2.21 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent as it offers the highest expected accuracy delta (0.042) for non-IID Dirichlet data, outweighing communication costs over the baseline Directed Ring. Adopted Trimm
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.0012). Historical data confirms 'mesh' outperforms the baseline 'directed_ring'. Per Ru
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 95.92%, test 92.37%, installed.

### Seed 17 (run `a17d04d8-edc3-452e-ac8c-54b9e75f77dc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 90.23% | 85.96% ± 4.04% | 95.77% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 94.57% | 89.31% ± 0.00% | 95.46% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 95.79% | 92.53% ± 0.00% | 95.25% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,294 | 95.38% | 92.09% ± 0.00% | 95.69% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 90.23% | 82.20% | 85.96% | 79.67% | – | – | – |
| ablation_training | ablation_training | 94.57% | 94.57% | 89.31% | 89.31% | +4.33 | +4.33 | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 92.53% | 92.53% | +1.22 | +5.55 | – |
| ablation_training | ablation_training | 95.38% | 95.38% | 92.09% | 92.09% | -0.41 | +5.15 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Switched to 'mesh' per TopologyAgent recommendation (confidence 0.75, delta +0.032) because the baseline directed_ring is too slow for non-IID Dirichlet(a=0.7) data on Jetson hardware; mesh offe
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent and AggregationAgent both strongly recommend 'mesh' and 'trimmed_mean' respectively, citing the superior performance (0.9457) observed in Trial 1 compared to the baseline. The ResourceAg
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance (0.9579) compared to the baseline and Trial 1, noting that mesh facilitates rapid gradient mixing essential for non-IID data. Th
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 95.79%, test 92.53%, installed.

### Seed 42 (run `d548ae6e-18a4-4b7e-ae01-184f40a6a871`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 93.94% | 90.30% ± 1.81% | 96.30% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.79% | 93.18% ± 0.00% | 95.31% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 95.24% | 91.42% ± 0.00% | 94.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 95.92% | 93.45% ± 0.00% | 95.28% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 93.94% | 92.12% | 90.30% | 88.19% | – | – | – |
| ablation_training | ablation_training | 95.79% | 95.79% | 93.18% | 93.18% | +1.85 | +1.85 | – |
| ablation_training | ablation_training | 95.24% | 95.24% | 91.42% | 91.42% | -0.54 | +1.31 | – |
| ablation_training | ablation_training | 95.92% | 95.92% | 93.45% | 93.45% | +0.68 | +1.99 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.65, Delta +0.024) over baseline directed_ring because non-IID Dirichlet(a=0.7) data causes severe class imbalance in ring topologies; mesh ensures faste
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the measured history, Trial 1 (mesh + trimmed_mean) achieved 0.9579 accuracy, significantly outperforming the baseline (directed_ring + fedavg at 0.9394). The TopologyAgent recommends 'mesh' due 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical evidence that it outperforms the baseline directed_ring topology by a significant margin (delta ~0.0185), which aligns with the non-IID Dirichlet_a0
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 95.92%, test 93.45%, installed.
