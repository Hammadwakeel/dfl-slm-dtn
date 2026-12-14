# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-14 19:50 UTC by `scripts/paper_campaign.py`.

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
| Baseline test accuracy | 72.12% ± 0.59 |
| Best model test accuracy | 81.70% ± 0.67 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.87% ± 0.72 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 71.33% | ablation_training | mesh | 35,518 | 80.86% ± 0.00% | n/a | 0 / 0 / 0 | 0.51 h |
| 17 | completed | 72.75% | ablation_training | mesh | 35,518 | 81.76% ± 0.79% | n/a | 0 / 0 / 0 | 0.46 h |
| 42 | completed | 72.27% | ablation_training | mesh | 35,518 | 82.49% ± 0.00% | n/a | 0 / 0 / 0 | 0.54 h |

### Seed 2026 (run `3dea800c-9507-4c24-866e-f7f39f1a0f93`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 71.70% | 71.33% ± 1.32% | 77.29% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 70.05% | 69.50% ± 3.09% | 77.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 80.58% | 80.32% ± 0.00% | 80.32% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 81.01% | 80.86% ± 0.00% | 80.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 71.70% | 69.66% | 71.33% | 69.65% | – | – | – |
| ablation_training | ablation_training | 70.05% | 66.41% | 69.50% | 65.84% | -1.65 | -1.65 | – |
| ablation_training | ablation_training | 80.58% | 80.58% | 80.32% | 80.32% | +10.54 | +8.88 | – |
| ablation_training | ablation_training | 81.01% | 81.01% | 80.86% | 80.86% | +0.43 | +9.32 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Switched to 'mesh' based on TopologyAgent's proposal (confidence 0.65, delta +0.035). Trial 1 showed that the 'star' topology underperformed the baseline ('directed_ring'), likely due to hub bot
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent recommends 'mesh' with high confidence (0.85) and a positive expected delta (+0.04), citing historical evidence that mesh outperforms star and ring in non-IID settings. This al
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 81.01%, test 80.86%, installed.

### Seed 17 (run `59d60203-021d-4b00-87e8-c855e418f7b4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.98% | 72.75% ± 4.25% | 79.20% |
| ablation_training | completed | star | baseline-lr1x-bs32 | 35,518 | 72.62% | 72.60% ± 3.20% | 78.28% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs64 | 35,518 | 70.29% | 70.10% ± 4.02% | 75.80% |
| ablation_training | completed | mesh | baseline-lr3x-bs64 | 35,518 | 81.49% | 81.76% ± 0.79% | 81.40% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.98% | 64.78% | 72.75% | 63.98% | – | – | – |
| ablation_training | ablation_training | 72.62% | 66.23% | 72.60% | 66.10% | -0.36 | -0.36 | – |
| ablation_training | ablation_training | 70.29% | 63.21% | 70.10% | 63.02% | -2.33 | -2.69 | – |
| ablation_training | ablation_training | 81.49% | 80.78% | 81.76% | 80.66% | +11.20 | +8.51 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: Agents unavailable: their safe default (star, data-size weighting).
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected bidirectional_ring topology per TopologyAgent recommendation as it offers a balanced trade-off between convergence speed and communication overhead compared to the baseline directed_ring and the 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker8), global val 81.90%, test 82.27%, installed.

### Seed 42 (run `30420fa8-dbb9-4f3d-a33d-ba6052f2c09b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 72.43% | 72.27% ± 4.00% | 76.32% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 83.06% | 82.49% ± 0.00% | 82.50% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 35,518 | 81.21% | 81.46% ± 0.00% | 81.52% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 35,518 | 80.78% | 80.87% ± 0.00% | 80.50% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 72.43% | 64.88% | 72.27% | 64.73% | – | – | – |
| ablation_training | ablation_training | 83.06% | 83.06% | 82.49% | 82.49% | +10.63 | +10.63 | – |
| ablation_training | ablation_training | 81.21% | 81.21% | 81.46% | 81.46% | -1.85 | +8.78 | – |
| ablation_training | ablation_training | 80.78% | 80.78% | 80.87% | 80.87% | -0.43 | +8.35 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: The TopologyAgent proposes 'mesh' with high confidence (0.85) and a positive expected accuracy delta (+0.032). Per Rule 1, this overrides the baseline's directed_ring because mesh provides faste
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the proven accuracy jump from Trial 1 (0.8306) compared to the baseline directed_ring, prioritizing information mixing for non-IID Dirichlet data. The Aggregat
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the measured history, Trial 1 achieved the highest validation accuracy (0.8306) with a mesh topology, trimmed_mean aggregation, semi_sync mode, lr_factor of 1.0, and batch_size of 32. The Topolog
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 83.06%, test 82.49%, installed.
