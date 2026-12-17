# Agentic end-to-end supervisor runs: FEMNIST, 2 seeds

Generated 2026-12-16 10:00 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a07 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 72.74% ± 0.10 |
| Best model test accuracy | 81.86% ± 0.83 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.86% ± 0.83 |
| Target met (seeds) | 0 / 2 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 72.65% | ablation_training | mesh | 35,518 | 81.04% ± 0.00% | n/a | 0 / 0 / 0 | 0.59 h |
| 17 | completed | 72.84% | ablation_training | mesh | 35,518 | 82.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.75 h |

### Seed 2026 (run `8238c4ba-6152-4b2c-b8ee-4733c3cf7403`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 73.07% | 72.65% ± 1.93% | 79.03% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.04% | 80.72% ± 4.36% | 82.02% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 81.63% | 81.04% ± 0.00% | 80.94% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 79.78% | 79.26% ± 4.20% | 80.66% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 73.07% | 69.86% | 72.65% | 69.18% | – | – | – |
| ablation_training | ablation_training | 81.04% | 69.24% | 80.72% | 69.19% | +7.97 | +7.97 | – |
| ablation_training | ablation_training | 81.63% | 81.63% | 81.04% | 81.04% | +0.59 | +8.56 | – |
| ablation_training | ablation_training | 79.78% | 68.78% | 79.26% | 68.18% | -1.85 | +6.71 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Following the rules: Topology defaults to 'mesh' as per Specialist proposal (Rule 1) due to high confidence and expected accuracy delta for non-IID data. Aggregation adopts 'trimmed_mean' from Aggregation
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.95, Delta +0.012) as it outperformed the baseline directed_ring on non-IID Dirichlet_a07 data; reverting to low-communication topologies risks convergen
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 81.63%, test 81.04%, installed.

### Seed 17 (run `2e523532-b910-40bb-bf7e-1f52d12cf18e`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.84% | 72.84% ± 3.31% | 78.92% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 82.60% | 82.14% ± 0.00% | 82.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 81.50% | 81.91% ± 0.00% | 82.04% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 82.76% | 82.69% ± 0.00% | 82.47% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.84% | 66.59% | 72.84% | 66.34% | – | – | – |
| ablation_training | ablation_training | 82.60% | 82.60% | 82.14% | 82.14% | +9.76 | +9.76 | – |
| ablation_training | ablation_training | 81.50% | 81.50% | 81.91% | 81.91% | -1.10 | +8.66 | – |
| ablation_training | ablation_training | 82.76% | 82.76% | 82.69% | 82.69% | +1.27 | +9.92 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf: 0.92, Delta: +0.045) over the baseline directed_ring to maximize gradient mixing for non-IID Dirichlet data, as per Rule 1. Aggregation: Selected 'trimme
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the proven 0.0926 accuracy gain from Trial 1 over the baseline, which is critical for non-IID Dirichlet splits with only 8 workers to ensure fast information m
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the measured history, Trial 1 (mesh + trimmed_mean + semi_sync + lr=1 + bs=32) achieved the peak validation accuracy of 0.8260. The ResourceAgent proposed switching to async mode, lr_factor=3.0, 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 82.76%, test 82.69%, installed.
