# Agentic end-to-end supervisor runs: FEMNIST, 3 seeds

Generated 2026-12-07 09:32 UTC by `scripts/paper_campaign.py`.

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
| dataset_split | dirichlet_a05 |
| rounds | 15 |
| local_epochs | 5 |
| measure_each_step | True |
| decision_policy | fixed |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 69.47% ± 0.50 |
| Best model test accuracy | 79.78% ± 1.36 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 81.20% ± 1.01 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 42 | completed | 69.89% | APG learned topology | learned | 112,830 | 80.39% ± 1.42% | n/a | 0 / 0 / 0 | 0.78 h |
| 17 | completed | 69.74% | APG learned topology | learned | 133,150 | 81.06% ± 0.73% | n/a | 0 / 0 / 0 | 0.75 h |
| 2026 | completed | 68.77% | APG learned topology | learned | 55,134 | 77.89% ± 1.47% | n/a | 0 / 0 / 0 | 0.87 h |

### Seed 42 (run `469c03fa-cb2a-45e2-9892-20f661d2c740`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 70.09% | 69.89% ± 3.92% | 78.46% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h64-drop35 | 112,830 | 73.00% | 72.72% ± 4.27% | 81.15% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 112,830 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-3-bs64 | 112,830 | 72.63% | 72.08% ± 4.27% | 80.89% |
| APG learned topology | completed | learned | hpo-adam-lr3e-3-bs64 | 112,830 | 80.52% | 80.39% ± 1.42% | 81.78% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 70.09% | 60.71% | 69.89% | 61.07% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h64-drop35 (112830 params) | 73.00% | 63.86% | 72.72% | 63.12% | +2.90 | +2.90 | yes |
| HPO | lr 0.003, batch 64 | 72.63% | 63.31% | 72.08% | 62.88% | -0.37 | +2.54 | yes |
| APG learned topology | learned (APG) topology | 80.52% | 77.35% | 80.39% | 77.32% | +7.89 | +10.43 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker1), global val 82.10%, test 81.90%, installed.

### Seed 17 (run `44cfc895-9336-452f-a337-b9f48c761c07`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.70% | 69.74% ± 3.63% | 75.57% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop0 | 133,150 | 75.95% | 75.88% ± 1.39% | 79.97% |
| HPO | completed |  | hpo-adam-lr1e-3-bs32 | 133,150 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs32 | 133,150 | 76.14% | 75.83% ± 1.15% | 79.87% |
| APG learned topology | completed | learned | hpo-adam-lr1e-3-bs32 | 133,150 | 81.61% | 81.06% ± 0.73% | 84.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.70% | 63.36% | 69.74% | 63.65% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (133150 params) | 75.95% | 72.28% | 75.88% | 72.48% | +6.25 | +6.25 | yes |
| HPO | lr 0.001, batch 32 | 76.14% | 73.00% | 75.83% | 73.22% | +0.19 | +6.44 | yes |
| APG learned topology | learned (APG) topology | 81.61% | 80.28% | 81.06% | 79.39% | +5.47 | +11.90 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker7), global val 82.08%, test 81.94%, installed.

### Seed 2026 (run `304e326b-7cc0-45ae-bb00-f43c468a8da6`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 35,518 | 69.10% | 68.77% ± 1.30% | 76.61% |
| NAS | completed |  | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 72.42% | 72.13% ± 0.84% | 79.22% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 55,134 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr1e-3-bs64 | 55,134 | 71.29% | 70.91% ± 1.17% | 79.26% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k3-conv-h64-drop0 | 55,134 | 78.74% | 77.89% ± 1.47% | 82.29% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 69.10% | 66.46% | 68.77% | 66.36% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k3-conv-h64-drop0 (55134 params) | 72.42% | 70.86% | 72.13% | 71.14% | +3.32 | +3.32 | yes |
| HPO | lr 0.001, batch 64 | 71.29% | 68.33% | 70.91% | 68.34% | -1.13 | +2.20 | no (reverted) |
| APG learned topology | learned (APG) topology | 78.74% | 75.81% | 77.89% | 75.17% | +7.45 | +9.64 | – |

Agent decisions:

1. run_nas chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. run_hpo chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. learn_topology chosen by policy_fixed: Fixed sequence (system default order): run_nas, run_hpo, learn_topology, optimize_topology, optimize_aggregation, optimize_sync.
1. finish_workflow chosen by policy_fixed: No search step remains.

Model left on every worker: APG learned topology (worker6), global val 80.20%, test 79.77%, installed.
