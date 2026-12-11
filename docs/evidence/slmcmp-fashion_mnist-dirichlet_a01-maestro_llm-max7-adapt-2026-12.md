# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-10 23:06 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 42.35% ± 4.29 |
| Best model test accuracy | 50.15% ± 12.42 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 65.12% ± 4.70 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 37.25% | ablation_training | star | 28,810 | 36.92% ± 13.80% | n/a | 0 / 0 / 0 | 0.49 h |
| 17 | completed | 42.07% | ablation_training | bidirectional_ring | 28,810 | 46.77% ± 7.25% | n/a | 0 / 0 / 0 | 0.50 h |
| 42 | completed | 47.74% | ablation_training | mesh | 28,810 | 66.76% ± 0.00% | n/a | 0 / 0 / 0 | 0.44 h |

### Seed 2026 (run `b932bf75-4c7b-4eda-b4c1-670016c1baa2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 37.43% | 37.25% ± 14.74% | 74.06% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 16.05% | 16.10% ± 6.52% | 24.07% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 28,810 | 37.49% | 36.92% ± 13.80% | 50.38% |
| ablation_training | completed | star | baseline-lr1x-bs64 | 28,810 | 37.43% | 37.08% ± 13.31% | 47.80% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 37.43% | 16.70% | 37.25% | 16.76% | – | – | – |
| ablation_training | ablation_training | 16.05% | 10.00% | 16.10% | 10.00% | -21.38 | -21.38 | – |
| ablation_training | ablation_training | 37.49% | 22.48% | 36.92% | 21.77% | +21.44 | +0.06 | – |
| ablation_training | ablation_training | 37.43% | 26.63% | 37.08% | 26.26% | -0.07 | -0.01 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent (confidence 0.85, delta +0.042) to accelerate gradient mixing for non-IID Dirichlet splits, overriding the baseline directed_ring which caused slow convergence. 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'star' to mitigate the catastrophic failure observed in Trial 1 (mesh topology with async/high lr), offering a balance between convergence speed and stability over the baselin
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'star' based on its superior stability and performance compared to 'mesh', which is the safe default when specialists align or when 'mesh' underperforms due to other factors (
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker3), global val 70.28%, test 69.88%, installed.

### Seed 17 (run `78853fd9-736a-46c1-8998-d9e271d1d68b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.18% | 42.07% ± 8.68% | 74.50% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 28,810 | 37.24% | 36.99% ± 3.41% | 53.06% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs32 | 28,810 | 45.40% | 45.26% ± 6.58% | 67.21% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 28,810 | 47.13% | 46.77% ± 7.25% | 68.39% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.18% | 25.98% | 42.07% | 26.18% | – | – | – |
| ablation_training | ablation_training | 37.24% | 33.37% | 36.99% | 33.23% | -4.94 | -4.94 | – |
| ablation_training | ablation_training | 45.40% | 39.05% | 45.26% | 38.71% | +8.16 | +3.22 | – |
| ablation_training | ablation_training | 47.13% | 38.48% | 46.77% | 38.52% | +1.73 | +4.95 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent as it maximizes gradient mixing for non-IID Dirichlet(a=0.1) data on 8 nodes, outweighing communication costs to prevent local minima (Conf: 0.85, Delta: +0.042). 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's bidirectional_ring is selected as it offers a balanced trade-off between the stability of directed_ring and the catastrophic failure of mesh in non-IID settings, with a positive expect
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected bidirectional_ring topology as it is the TopologyAgent's recommendation and matches the highest performing historical configuration (Trial 2). Adopted fedavg aggregation per AggregationAgent's pr
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker6), global val 59.28%, test 58.73%, installed.

### Seed 42 (run `6150cde1-306c-4349-a19b-ff529008d73b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 48.01% | 47.74% ± 6.57% | 50.80% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 64.08% | 63.55% ± 0.00% | 64.17% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,810 | 67.90% | 66.76% ± 0.00% | 69.76% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,810 | 60.35% | 59.86% ± 0.00% | 63.70% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 48.01% | 37.52% | 47.74% | 38.48% | – | – | – |
| ablation_training | ablation_training | 64.08% | 64.08% | 63.55% | 63.55% | +16.08 | +16.08 | – |
| ablation_training | ablation_training | 67.90% | 67.90% | 66.76% | 66.76% | +3.82 | +19.89 | – |
| ablation_training | ablation_training | 60.35% | 60.35% | 59.86% | 59.86% | -7.55 | +12.34 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The baseline (directed_ring) achieved only 0.4801 accuracy, indicating significant information mixing bottlenecks in the non-IID Dirichlet(a=0.1) setting. The TopologyAgent's 'mesh' proposal offers a high
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent proposes 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.015). Historical data confirms mesh outperforms directed_ring significantly on non-IID fa
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.025), citing its superior performance over the baseline directed_ring in non-IID settings; this o
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 67.90%, test 66.76%, installed.
