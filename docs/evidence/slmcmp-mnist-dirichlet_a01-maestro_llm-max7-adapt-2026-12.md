# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-10 19:22 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 53.70% ± 5.36 |
| Best model test accuracy | 88.87% ± 4.51 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 88.87% ± 4.51 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 59.24% | ablation_training | mesh | 32,794 | 93.33% ± 0.00% | n/a | 0 / 0 / 0 | 0.42 h |
| 17 | completed | 46.45% | ablation_training | mesh | 32,794 | 82.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.43 h |
| 42 | completed | 55.41% | ablation_training | mesh | 32,794 | 90.60% ± 0.00% | n/a | 0 / 0 / 0 | 0.56 h |

### Seed 2026 (run `584ba699-e3b7-439f-b822-486edecb6872`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 58.63% | 59.24% ± 7.91% | 73.78% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 91.17% | 91.85% ± 0.00% | 92.84% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 92.37% | 93.33% ± 0.00% | 94.07% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 91.97% | 92.89% ± 0.00% | 93.33% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.63% | 49.52% | 59.24% | 49.66% | – | – | – |
| ablation_training | ablation_training | 91.17% | 91.17% | 91.85% | 91.85% | +32.54 | +32.54 | – |
| ablation_training | ablation_training | 92.37% | 92.37% | 93.33% | 93.33% | +1.20 | +33.74 | – |
| ablation_training | ablation_training | 91.97% | 91.97% | 92.89% | 92.89% | -0.40 | +33.34 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's proposal (mesh) is selected because the baseline used directed_ring and non-IID data requires rapid information mixing to overcome local optima; mesh offers the fastest convergence des
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Selected 'mesh' per TopologyAgent recommendation (confidence 0.95) as it yielded the highest historical accuracy (0.9117 vs 0.5863 baseline). Resources: Adopted ResourceAgent's 'semi_sync', 'lr_
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical superiority over 'directed_ring', which is the safe default when specialists disagree (Topology vs Resources). The AggregationAgent strongly support
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 92.37%, test 93.33%, installed.

### Seed 17 (run `a43eaf96-2d83-4582-a0ed-5645523910c6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 46.48% | 46.45% ± 6.45% | 63.72% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 68.02% | 67.70% ± 12.55% | 71.88% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 82.93% | 82.69% ± 0.00% | 83.79% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 77.78% | 77.88% ± 0.00% | 79.08% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.48% | 37.24% | 46.45% | 37.48% | – | – | – |
| ablation_training | ablation_training | 68.02% | 34.99% | 67.70% | 35.01% | +21.53 | +21.53 | – |
| ablation_training | ablation_training | 82.93% | 82.93% | 82.69% | 82.69% | +14.92 | +36.45 | – |
| ablation_training | ablation_training | 77.78% | 77.78% | 77.88% | 77.88% | -5.15 | +31.30 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' per TopologyAgent (confidence 0.85, delta +0.042). Directed ring is too slow for 8-node non-IID mixing; star risks instability. Mesh maximizes gradient mixing despite higher commu
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the owner of this dimension and its proposal (confidence 0.85) directly builds upon the successful Trial 1 configuration which outperformed the baselin
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 2's superior performance (0.8293) over the baseline and Trial 1, noting that mesh offers fastest mixing for non-IID data. The AggregationAgent strongly s
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 82.93%, test 82.69%, installed.

### Seed 42 (run `7e569880-5fad-4369-adf9-e0bad17c3ef7`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 55.34% | 55.41% ± 6.14% | 77.58% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 87.71% | 88.14% ± 0.00% | 86.35% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 89.96% | 90.60% ± 0.00% | 87.87% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 88.78% | 89.51% ± 0.00% | 87.81% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 55.34% | 40.22% | 55.41% | 40.01% | – | – | – |
| ablation_training | ablation_training | 87.71% | 87.71% | 88.14% | 88.14% | +32.37 | +32.37 | – |
| ablation_training | ablation_training | 89.96% | 89.96% | 90.60% | 90.60% | +2.25 | +34.62 | – |
| ablation_training | ablation_training | 88.78% | 88.78% | 89.51% | 89.51% | -1.18 | +33.44 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (confidence 0.85, delta +0.042) over the baseline directed_ring to maximize information mixing in non-IID settings, per Rule 1. Aggregation: Retained 'fedavg' f
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the proven best performer (0.8771 vs baseline 0.5534) and offers a positive expected accuracy delta; switching to star would be suboptimal given the st
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical data showing it yields the highest accuracy (0.8996) compared to 'directed_ring', which is the safe default when specialists disagree; here, the spe
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 89.96%, test 90.60%, installed.
