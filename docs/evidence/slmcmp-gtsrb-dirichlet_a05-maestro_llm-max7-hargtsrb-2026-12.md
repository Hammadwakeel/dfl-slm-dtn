# Agentic end-to-end supervisor runs: GTSRB, 3 seeds

Generated 2026-12-28 07:28 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 82.33% ± 1.58 |
| Best model test accuracy | 92.60% ± 0.94 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 92.60% ± 0.94 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 83.17% | ablation_training | mesh | 33,643 | 92.64% ± 0.00% | n/a | 0 / 0 / 0 | 0.48 h |
| 17 | completed | 80.11% | ablation_training | mesh | 33,643 | 91.43% ± 0.00% | n/a | 0 / 0 / 0 | 0.48 h |
| 42 | completed | 83.70% | ablation_training | mesh | 33,643 | 93.73% ± 0.00% | n/a | 0 / 0 / 0 | 0.47 h |

### Seed 2026 (run `209b3715-4d96-4b9d-9537-8a669f068e7f`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 88.80% | 83.17% ± 2.18% | 91.66% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.44% | 92.64% ± 0.00% | 98.07% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.21% | 92.60% ± 0.00% | 98.10% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.34% | 93.00% ± 0.00% | 98.31% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 88.80% | 84.34% | 83.17% | 79.39% | – | – | – |
| ablation_training | ablation_training | 98.44% | 98.44% | 92.64% | 92.64% | +9.64 | +9.64 | – |
| ablation_training | ablation_training | 98.21% | 98.21% | 92.60% | 92.60% | -0.23 | +9.41 | – |
| ablation_training | ablation_training | 98.34% | 98.34% | 93.00% | 93.00% | +0.13 | +9.54 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): For the GTSRB non-IID (Dirichlet alpha=0.05) task on Jetson workers, the TopologyAgent's recommendation to switch from directed_ring to mesh is selected due to its high confidence (0.85) and significant e
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the massive performance delta (+0.0964) observed in Trial 1 compared to the baseline directed_ring, which is critical for non-IID GTSRB data; this recommendati
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on its superior performance in Trial 1 (0.9844) compared to the baseline and semi-sync variants, with a high confidence of 0.95. The AggregationAgent strongly sup
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.44%, test 92.64%, installed.

### Seed 17 (run `2834d14c-8528-4a2b-89b0-346c0df79954`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 85.42% | 80.11% ± 2.54% | 90.99% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.53% | 91.26% ± 0.00% | 97.03% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.63% | 91.43% ± 0.00% | 97.27% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 96.40% | 90.88% ± 0.00% | 97.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 85.42% | 81.20% | 80.11% | 77.01% | – | – | – |
| ablation_training | ablation_training | 96.53% | 96.53% | 91.26% | 91.26% | +11.11 | +11.11 | – |
| ablation_training | ablation_training | 96.63% | 96.63% | 91.43% | 91.43% | +0.10 | +11.22 | – |
| ablation_training | ablation_training | 96.40% | 96.40% | 90.88% | 90.88% | -0.23 | +10.99 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): For the GTSRB non-IID (Dirichlet a=0.05) scenario on Jetson hardware, the TopologyAgent's 'mesh' recommendation is selected over the baseline 'directed_ring' due to its higher confidence (0.75) and positi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical evidence that it outperforms directed_ring by ~0.11 accuracy for GTSRB non-IID splits; this aligns with the AggregationAgent's preference for trimme
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' as it is the highest performing configuration in history (0.9653-0.9663), vastly outperforming the directed_ring baseline. Aggregation: Use 'trimmed_mean' as recommended by the Aggr
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 96.63%, test 91.43%, installed.

### Seed 42 (run `03a2ce43-f7fe-4414-926e-3ea57003db17`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 33,643 | 87.83% | 83.70% ± 3.86% | 93.68% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.65% | 93.48% ± 0.00% | 98.10% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 97.86% | 93.48% ± 0.00% | 98.19% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 33,643 | 98.16% | 93.73% ± 0.00% | 98.51% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 87.83% | 81.94% | 83.70% | 77.40% | – | – | – |
| ablation_training | ablation_training | 97.65% | 97.65% | 93.48% | 93.48% | +9.83 | +9.83 | – |
| ablation_training | ablation_training | 97.86% | 97.86% | 93.48% | 93.48% | +0.20 | +10.03 | – |
| ablation_training | ablation_training | 98.16% | 98.16% | 93.73% | 93.73% | +0.31 | +10.34 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent (Rule 1) as it offers the highest expected accuracy delta (0.042) for non-IID GTSRB data, outweighing communication costs on Trial 1. Adopted 'trimmed_mean' aggr
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.012), which is the dominant factor per Rule 4 over the ResourceAgent's preference for 'semi_sync'
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent recommendation (confidence 0.95) as it consistently outperforms 'directed_ring' and matches the high-performing configurations of previous trials. Resources: Ad
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.16%, test 93.73%, installed.
