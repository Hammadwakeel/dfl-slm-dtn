# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-14 10:50 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 94.55% ± 1.61 |
| Best model test accuracy | 98.29% ± 0.84 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.48% ± 0.58 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 94.96% | ablation_training | mesh | 32,794 | 98.84% ± 0.00% | n/a | 0 / 0 / 0 | 0.41 h |
| 17 | completed | 92.41% | ablation_training | mesh | 32,794 | 98.93% ± 0.00% | n/a | 0 / 0 / 0 | 0.42 h |
| 42 | completed | 96.28% | ablation_training | star | 32,794 | 97.09% ± 0.36% | n/a | 0 / 0 / 0 | 0.38 h |

### Seed 2026 (run `aca45ff6-9da5-46f9-9e0c-a0ce37552dbc`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.52% | 94.96% ± 3.94% | 95.19% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.55% | 98.84% ± 0.00% | 98.80% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.40% | 98.67% ± 0.00% | 98.80% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.47% | 98.75% ± 0.00% | 98.79% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.52% | 87.41% | 94.96% | 88.02% | – | – | – |
| ablation_training | ablation_training | 98.55% | 98.55% | 98.84% | 98.84% | +4.03 | +4.03 | – |
| ablation_training | ablation_training | 98.40% | 98.40% | 98.67% | 98.67% | -0.15 | +3.88 | – |
| ablation_training | ablation_training | 98.47% | 98.47% | 98.75% | 98.75% | +0.07 | +3.95 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.75, Delta +0.032) as it offers superior information mixing for non-IID Dirichlet(0.7) data compared to the baseline's directed_ring, and is safe given s
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 1's superior performance (0.9855) over the baseline directed_ring, noting that global information mixing is critical for non-IID MNIST data; switching to
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the highest-performing configuration (0.9855) and offers the fastest mixing for non-IID data; switching to a ring would risk accuracy degradation. Aggr
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.55%, test 98.84%, installed.

### Seed 17 (run `077a95e6-f127-44ae-9f24-63f09c2ca42b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 92.36% | 92.41% ± 4.86% | 97.71% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.68% | 98.93% ± 0.00% | 98.78% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.17% | 98.41% ± 0.31% | 98.37% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.47% | 98.59% ± 0.00% | 98.58% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 92.36% | 85.20% | 92.41% | 85.42% | – | – | – |
| ablation_training | ablation_training | 98.68% | 98.68% | 98.93% | 98.93% | +6.33 | +6.33 | – |
| ablation_training | ablation_training | 98.17% | 97.55% | 98.41% | 97.59% | -0.51 | +5.81 | – |
| ablation_training | ablation_training | 98.47% | 98.47% | 98.59% | 98.59% | +0.30 | +6.11 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it offers the highest expected accuracy delta (0.032) for non-IID Dirichlet(0.7) splits on 8 workers, ensuring rapid convergence despite higher communication
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the proven success of Trial 1 (0.9868 accuracy) over the baseline directed ring, which is adopted as the safe default when specialists align or history favors 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical superiority over directed_ring (0.9868 vs 0.9236). The AggregationAgent strongly supports 'trimmed_mean' as the critical factor for handling non-IID
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.68%, test 98.93%, installed.

### Seed 42 (run `f00653e2-a57d-4a6e-b101-1a3027210477`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 96.22% | 96.28% ± 1.20% | 96.90% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 32,794 | 96.75% | 96.95% ± 0.40% | 97.56% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 32,794 | 97.01% | 97.09% ± 0.36% | 97.66% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 32,794 | 96.94% | 96.86% ± 0.74% | 97.00% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 96.22% | 93.62% | 96.28% | 93.72% | – | – | – |
| ablation_training | ablation_training | 96.75% | 95.98% | 96.95% | 96.36% | +0.53 | +0.53 | – |
| ablation_training | ablation_training | 97.01% | 96.45% | 97.09% | 96.58% | +0.26 | +0.79 | – |
| ablation_training | ablation_training | 96.94% | 95.77% | 96.86% | 95.71% | -0.07 | +0.72 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent proposed 'mesh' with a high confidence (0.85) and positive expected accuracy delta (+0.012), arguing that mesh is superior for non-IID data mixing. However, the AggregationAgent's propos
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'star' from TopologyAgent as it is the safe default and aligns with the highest performing trials (Trial 1 & 2) which outperformed the baseline directed_ring. Resources: Adopt batch_size=6
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 97.48%, test 97.66%, installed.
