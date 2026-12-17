# Agentic end-to-end supervisor runs: MNIST, 1 seed

Generated 2026-12-16 08:38 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 96.56% |
| Best model test accuracy | 98.60% |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.60% |
| Target met (seeds) | 0 / 1 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 42 | completed | 96.56% | ablation_training | mesh | 32,794 | 98.60% ± 0.00% | n/a | 0 / 0 / 0 | 0.50 h |

### Seed 42 (run `f952bd1d-03c3-4712-883b-772491a811c4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.50% | 96.56% ± 0.93% | 97.16% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.10% | 98.09% ± 0.12% | 97.79% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.50% | 98.67% ± 0.00% | 98.30% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.63% | 98.60% ± 0.00% | 98.68% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.50% | 95.32% | 96.56% | 95.32% | – | – | – |
| ablation_training | ablation_training | 98.10% | 97.92% | 98.09% | 97.82% | +1.61 | +1.61 | – |
| ablation_training | ablation_training | 98.50% | 98.50% | 98.67% | 98.67% | +0.40 | +2.00 | – |
| ablation_training | ablation_training | 98.63% | 98.63% | 98.60% | 98.60% | +0.13 | +2.14 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' to maximize information mixing for non-IID Dirichlet(0.7) data, with a high confidence (0.85) and expected delta of +0.012, superseding the baseline's directed_ring whi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the proven high-performing configuration (Trial 1) with a positive expected delta (+0.016), outweighing the safe default 'star'. Aggregation: Selected 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the owner of this dimension and aligns with Trial 2's success; no conflict exists here. Aggregation: Adopted 'trimmed_mean' from AggregationAgent as it
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.63%, test 98.60%, installed.
