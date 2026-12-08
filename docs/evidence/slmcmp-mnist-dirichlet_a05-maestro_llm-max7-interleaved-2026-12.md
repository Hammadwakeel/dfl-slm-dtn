# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-07 21:07 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 5 |
| local_epochs | 3 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.20% ± 2.07 |
| Best model test accuracy | 98.56% ± 0.12 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.56% ± 0.12 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 96.40% | ablation_training | mesh | 32,794 | 98.71% ± 0.00% | n/a | 0 / 0 / 0 | 0.38 h |
| 17 | completed | 91.43% | ablation_training | mesh | 32,794 | 98.56% ± 0.00% | n/a | 0 / 0 / 0 | 0.45 h |
| 42 | completed | 94.77% | ablation_training | mesh | 32,794 | 98.41% ± 0.00% | n/a | 0 / 0 / 0 | 0.49 h |

### Seed 2026 (run `1e03f03d-7049-4c74-946d-105a59db2add`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.63% | 96.40% ± 1.07% | 97.91% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 32,794 | 98.15% | 98.66% ± 0.00% | 98.40% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.15% | 98.57% ± 0.00% | 98.22% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.42% | 98.71% ± 0.00% | 98.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.63% | 93.60% | 96.40% | 94.38% | – | – | – |
| ablation_training | ablation_training | 98.15% | 98.15% | 98.66% | 98.66% | +2.52 | +2.52 | – |
| ablation_training | ablation_training | 98.15% | 98.15% | 98.57% | 98.57% | +0.00 | +2.52 | – |
| ablation_training | ablation_training | 98.42% | 98.42% | 98.71% | 98.71% | +0.27 | +2.79 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent recommendation to mitigate straggler effects and improve gradient mixing for non-IID data, overriding the baseline directed_ring despite higher communication cost.
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the high success of Trial 1 (0.9815 vs baseline 0.9563), which is the safe default when specialists agree or when data non-IID characteristics favor rapid mixi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' per TopologyAgent as it is the owner of this dimension and aligns with the high-performing configurations (Trial 1 & 2) that achieved 0.9815 accuracy. Resources: Selected sync_mod
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.42%, test 98.71%, installed.

### Seed 17 (run `63d0c590-238a-42ec-a517-89f36c449668`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.23% | 91.43% ± 3.49% | 96.90% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 97.85% | 97.98% ± 0.54% | 98.01% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.37% | 98.57% ± 0.00% | 98.55% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 98.62% | 98.56% ± 0.00% | 98.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.23% | 85.61% | 91.43% | 85.95% | – | – | – |
| ablation_training | ablation_training | 97.85% | 96.27% | 97.98% | 96.57% | +6.62 | +6.62 | – |
| ablation_training | ablation_training | 98.37% | 98.37% | 98.57% | 98.57% | +0.51 | +7.14 | – |
| ablation_training | ablation_training | 98.62% | 98.62% | 98.56% | 98.56% | +0.25 | +7.39 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.75, Delta +0.035) over baseline directed_ring to maximize gradient mixing for non-IID data, as per Rule 1 and the high expected accuracy gain.
Aggregati
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.85, Delta +0.012) as it demonstrated a massive accuracy jump over the baseline in Trial 1 and offers superior gradient mixing for non-IID data. Aggregat
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Resources: Selected 'semi_sync', lr=3.0, and batch_size=64 based on ResourceAgent's proposal. Although Trial 2 used semi_sync with lower hyperparameters to achieve 0.9837, the ResourceAgent argues that Tr
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.62%, test 98.56%, installed.

### Seed 42 (run `88652cf1-8852-45a9-9694-10c45c365e53`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 94.59% | 94.77% ± 2.76% | 96.16% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 32,794 | 97.60% | 97.64% ± 0.45% | 97.64% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 97.88% | 97.88% ± 0.00% | 97.76% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 32,794 | 98.45% | 98.41% ± 0.00% | 98.30% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 94.59% | 90.28% | 94.77% | 90.15% | – | – | – |
| ablation_training | ablation_training | 97.60% | 96.65% | 97.64% | 96.52% | +3.00 | +3.00 | – |
| ablation_training | ablation_training | 97.88% | 97.88% | 97.88% | 97.88% | +0.29 | +3.29 | – |
| ablation_training | ablation_training | 98.45% | 98.45% | 98.41% | 98.41% | +0.57 | +3.86 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopt 'mesh' from TopologyAgent as it is the proven high-performance configuration (Trial 1) for non-IID MNIST with 8 workers; switching to a lower-cost topology risks accuracy degradation which
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' based on Trial 2's superior performance (0.9788) over the baseline and Trial 1, citing rapid information mixing for non-IID data. This aligns with the dimensi
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 98.45%, test 98.41%, installed.

Errors recorded during the run:

- ablation_training failed: Could not reach worker7 to check training status: <urlopen error timed out>
