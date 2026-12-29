# Agentic end-to-end supervisor runs: UCI_HAR, 3 seeds

Generated 2026-12-28 23:50 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 55.51% ± 4.16 |
| Best model test accuracy | 71.30% ± 12.85 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 71.30% ± 12.85 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 57.61% | ablation_training | mesh | 28,294 | 89.07% ± 0.00% | n/a | 0 / 0 / 0 | 0.23 h |
| 17 | completed | 49.70% | ablation_training | mesh | 28,294 | 59.14% ± 0.00% | n/a | 0 / 0 / 0 | 0.26 h |
| 42 | completed | 59.22% | ablation_training | mesh | 28,294 | 65.69% ± 0.00% | n/a | 0 / 0 / 0 | 0.19 h |

### Seed 2026 (run `9af46977-3f59-4a60-bbaa-1aac6d1ff875`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 58.25% | 57.61% ± 18.56% | 79.70% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 85.19% | 81.37% ± 0.00% | 82.92% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 93.61% | 89.07% ± 0.00% | 87.60% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 91.44% | 89.21% ± 0.00% | 82.07% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 58.25% | 29.48% | 57.61% | 30.95% | – | – | – |
| ablation_training | ablation_training | 85.19% | 85.19% | 81.37% | 81.37% | +26.94 | +26.94 | – |
| ablation_training | ablation_training | 93.61% | 93.61% | 89.07% | 89.07% | +8.42 | +35.36 | – |
| ablation_training | ablation_training | 91.44% | 91.44% | 89.21% | 89.21% | -2.17 | +33.19 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected 'mesh' topology per TopologyAgent as it offers the fastest gradient mixing for high non-IID heterogeneity (Dirichlet a=0.1), with an expected delta of +0.042 outweighing communication costs. Adop
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it is the proven high-performing configuration (0.8519) compared to the baseline ring topology; repeating this maximizes accuracy given the non-IID Dirichlet
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Based on the measured history, Trial 2 achieved the peak accuracy (0.9361) using a mesh topology, trimmed_mean aggregation, semi_sync mode, and batch_size=32. The TopologyAgent proposes 'mesh' which align
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 93.61%, test 89.07%, installed.

### Seed 17 (run `4efb9730-74da-4cf8-895f-58de59516f6d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 51.17% | 49.70% ± 16.23% | 80.56% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 60.60% | 58.84% ± 0.00% | 49.75% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 56.39% | 53.82% ± 0.00% | 48.19% |
| ablation_training | completed | mesh | baseline-lr1x-bs32 | 28,294 | 61.01% | 59.14% ± 0.00% | 50.04% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 51.17% | 34.24% | 49.70% | 32.68% | – | – | – |
| ablation_training | ablation_training | 60.60% | 60.60% | 58.84% | 58.84% | +9.43 | +9.43 | – |
| ablation_training | ablation_training | 56.39% | 56.39% | 53.82% | 53.82% | -4.21 | +5.21 | – |
| ablation_training | ablation_training | 61.01% | 61.01% | 59.14% | 59.14% | +4.62 | +9.83 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.75, Delta +0.042) over baseline directed_ring because non-IID Dirichlet splits on Jetson hardware suffer from slow information mixing; mesh maximizes co
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 1's superior performance (0.6060 vs baseline 0.5117) and high confidence in handling non-IID data; this is retained as it maximizes accuracy without viol
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on historical evidence that it outperforms directed_ring and larger batch sizes, with a high confidence (0.95) and positive expected accuracy delta (+0.0443). The
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 61.01%, test 59.14%, installed.

### Seed 42 (run `74116629-b59c-42f3-abda-32e38ef8b0c4`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,294 | 60.36% | 59.22% ± 9.54% | 85.61% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 67.93% | 64.71% ± 0.00% | 65.05% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 68.89% | 65.69% ± 0.00% | 65.85% |
| ablation_training | completed | mesh | baseline-lr1x-bs64 | 28,294 | 68.61% | 65.59% ± 0.00% | 65.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 60.36% | 43.75% | 59.22% | 41.13% | – | – | – |
| ablation_training | ablation_training | 67.93% | 67.93% | 64.71% | 64.71% | +7.57 | +7.57 | – |
| ablation_training | ablation_training | 68.89% | 68.89% | 65.69% | 65.69% | +0.95 | +8.53 | – |
| ablation_training | ablation_training | 68.61% | 68.61% | 65.59% | 65.59% | -0.27 | +8.25 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Selected Mesh topology per TopologyAgent recommendation as it offers the fastest convergence for non-IID data, outweighing communication costs given the secondary objective is subordinate to accuracy. Ado
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' to maximize information mixing for the non-IID Dirichlet_a01 split, which aligns with Trial 1's success (0.6793 vs baseline 0.6036). The AggregationAgent strongly suppo
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent as it aligns with the highest performing configuration (Trial 2) and avoids unnecessary communication overhead compared to directed_ring while maintaining robus
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 68.89%, test 65.69%, installed.
