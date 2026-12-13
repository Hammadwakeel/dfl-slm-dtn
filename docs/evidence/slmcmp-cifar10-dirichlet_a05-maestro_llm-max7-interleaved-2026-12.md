# Agentic end-to-end supervisor runs: CIFAR10, 3 seeds

Generated 2026-12-13 02:02 UTC by `scripts/paper_campaign.py`.

Each seed is one independent run of the autonomous supervisor on the real
8-Jetson cluster. The on-device SLM (Qwen3.5 4B on the master Jetson) chooses
every improvement step from the allowed tools; fixed rules only start the
baseline, compress a model that met the target and stop the run. Accuracy is
the coordinator's global evaluation of every worker's model on the official
test split (mean over the 8 workers); decisions use the global validation split.

## Goal

| Setting | Value |
|---|---|
| dataset | cifar10 |
| target_accuracy | 0.995 |
| max_experiments | 7 |
| time_budget_minutes | 1080 |
| dataset_split | dirichlet_a05 |
| rounds | 20 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | maestro_llm |
| link_bandwidth_mbps | None |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.07% ± 0.76 |
| Best model test accuracy | 79.86% ± 5.29 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.68% ± 2.72 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 68.47% | ablation_training | star | 324,394 | 72.38% ± 3.80% | n/a | 0 / 0 / 0 | 2.97 h |
| 17 | completed | 68.61% | ablation_training | mesh | 324,394 | 83.50% ± 0.00% | n/a | 0 / 0 / 0 | 3.89 h |
| 42 | completed | 70.13% | ablation_training | mesh | 324,394 | 83.70% ± 0.00% | n/a | 0 / 0 / 0 | 4.18 h |

### Seed 2026 (run `2a3f05e3-dd4c-4a22-a2a0-5dfd74f0d0c1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 68.92% | 68.47% ± 3.63% | 76.04% |
| ablation_training | completed | mesh | baseline-lr3x-bs8 | 324,394 | 65.12% | 64.78% ± 8.31% | 72.72% |
| ablation_training | completed | bidirectional_ring | baseline-lr1x-bs8 | 324,394 | 67.73% | 67.05% ± 7.04% | 75.07% |
| ablation_training | completed | star | baseline-lr1x-bs8 | 324,394 | 72.77% | 72.38% ± 3.80% | 82.67% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 68.92% | 61.54% | 68.47% | 61.22% | – | – | – |
| ablation_training | ablation_training | 65.12% | 48.66% | 64.78% | 48.70% | -3.80 | -3.80 | – |
| ablation_training | ablation_training | 67.73% | 55.26% | 67.05% | 55.09% | +2.61 | -1.19 | – |
| ablation_training | ablation_training | 72.77% | 66.44% | 72.38% | 66.85% | +5.04 | +3.85 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent's proposal (mesh) is selected as it offers the highest expected accuracy delta (0.032) and confidence (0.85), which outweighs the baseline directed_ring; mesh topology maximizes informat
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent proposes 'bidirectional_ring' to mitigate the slow mixing of the baseline while avoiding the instability of Trial 1's mesh topology; this is selected as it offers a balanced trade-off wi
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'star' per TopologyAgent recommendation as the safe default; while Trial 2 (bidirectional_ring) performed best among tested configs, the star topology offers superior convergence speed f
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker5), global val 78.30%, test 77.84%, installed.

### Seed 17 (run `b78818eb-00f7-4e47-b383-b7eeff466044`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 69.18% | 68.61% ± 5.95% | 77.29% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.82% | 83.98% ± 0.00% | 84.96% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.40% | 83.13% ± 0.00% | 84.82% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.96% | 83.50% ± 0.00% | 84.72% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.18% | 59.08% | 68.61% | 57.08% | – | – | – |
| ablation_training | ablation_training | 83.82% | 83.82% | 83.98% | 83.98% | +14.64 | +14.64 | – |
| ablation_training | ablation_training | 83.40% | 83.40% | 83.13% | 83.13% | -0.42 | +14.22 | – |
| ablation_training | ablation_training | 83.96% | 83.96% | 83.50% | 83.50% | +0.56 | +14.78 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf 0.85, Delta +0.032) over baseline directed_ring to mitigate slow information mixing in high-heterogeneity CIFAR-10/Dirichlet(0.5) settings. Resources: Rej
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the proven superiority of this topology over directed_ring for non-IID CIFAR-10 tasks (0.8382 vs 0.6918), with high confidence and zero expected delta risk. Th
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on Trial 1's superior performance (0.8382) over the baseline and Trial 2, with high confidence (0.95). The AggregationAgent strongly supports 'trimmed_mean' as it
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 83.96%, test 83.50%, installed.

### Seed 42 (run `bb33589c-7a54-4ad1-8482-a98dd28935d2`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 324,394 | 70.46% | 70.13% ± 3.81% | 82.54% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 83.88% | 83.38% ± 0.00% | 82.94% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 84.60% | 83.70% ± 0.00% | 83.61% |
| ablation_training | completed | mesh | baseline-lr1x-bs8 | 324,394 | 84.34% | 83.94% ± 0.00% | 84.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.46% | 63.06% | 70.13% | 61.65% | – | – | – |
| ablation_training | ablation_training | 83.88% | 83.88% | 83.38% | 83.38% | +13.42 | +13.42 | – |
| ablation_training | ablation_training | 84.60% | 84.60% | 83.70% | 83.70% | +0.72 | +14.14 | – |
| ablation_training | ablation_training | 84.34% | 84.34% | 83.94% | 83.94% | -0.26 | +13.88 | – |

Agent decisions:

1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): Topology: Adopted 'mesh' from TopologyAgent (Conf: 0.85, Delta: +0.042). The directed_ring baseline suffered from slow mixing in non-IID settings; mesh provides all-to-all averaging which is critical for 
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' based on the proven superiority of Trial 1 (0.8388) over baseline, with high confidence and positive expected delta; this is retained as it maximizes gradient mixing fo
1. ablation_training chosen by policy_maestro_llm: FL-MAESTRO agents (4 calls, 1 debate round(s)): The TopologyAgent recommends 'mesh' with high confidence (0.95) and a positive expected accuracy delta (+0.008), driven by historical data showing mesh outperforms directed_ring for non-IID CIFAR-10. The 
1. finish_workflow chosen by policy_maestro_llm: 3 of 3 configurations trained (maestro_llm).

Model left on every worker: ablation_training (worker1), global val 84.60%, test 83.70%, installed.
