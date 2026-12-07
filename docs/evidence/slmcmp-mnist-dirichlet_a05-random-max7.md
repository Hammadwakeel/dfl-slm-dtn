# Agentic end-to-end supervisor runs: MNIST, 3 seeds

Generated 2026-12-06 11:47 UTC by `scripts/paper_campaign.py`.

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
| decision_policy | random |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 94.29% ± 1.81 |
| Best model test accuracy | 98.66% ± 0.35 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 98.76% ± 0.23 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 95.72% | APG learned topology | learned | 32,794 | 98.69% ± 0.11% | n/a | 0 / 1 / 0 | 0.64 h |
| 17 | completed | 91.74% | Measurement | mesh | 129,770 | 99.08% ± 0.00% | n/a | 0 / 1 / 0 | 0.77 h |
| 42 | completed | 95.42% | APG learned topology | learned | 32,794 | 98.21% ± 0.20% | n/a | 0 / 1 / 0 | 0.79 h |

### Seed 2026 (run `03dae0f1-ae6e-4884-9633-317a1b2ccde1`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.16% | 95.72% ± 1.62% | 97.72% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | baseline | 32,794 | 96.58% | 97.07% ± 0.98% | 97.92% |
| Aggregation sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | baseline | 32,794 | 94.44% | 94.82% ± 4.29% | 97.42% |
| APG learned topology | completed | learned | baseline | 32,794 | 98.16% | 98.69% ± 0.11% | 98.59% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.16% | 92.48% | 95.72% | 92.89% | – | – | – |
| Topology sweep | topology chain | 96.58% | 95.15% | 97.07% | 95.77% | +1.42 | +1.42 | yes |
| Aggregation sweep | aggregation fedavg | 94.44% | 85.53% | 94.82% | 85.45% | -2.15 | -0.73 | no (reverted) |
| APG learned topology | learned (APG) topology | 98.16% | 98.10% | 98.69% | 98.48% | +3.73 | +3.00 | – |

Agent decisions:

1. optimize_topology chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. optimize_aggregation chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: APG learned topology (worker7), global val 98.28%, test 98.65%, installed.

### Seed 17 (run `43e6ae21-be82-4762-8061-9280d686106c`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 91.58% | 91.74% ± 2.87% | 96.70% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | baseline | 32,794 | 98.33% | 98.61% ± 0.00% | 98.50% |
| HPO | completed |  | hpo-adam-lr1e-3-bs64 | 32,794 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr1e-3-bs64 | 32,794 | 98.42% | 98.39% ± 0.00% | 98.46% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop0 | 129,770 | 98.93% | 99.08% ± 0.00% | 98.88% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 91.58% | 87.81% | 91.74% | 88.28% | – | – | – |
| Topology sweep | topology mesh | 98.33% | 98.33% | 98.61% | 98.61% | +6.76 | +6.76 | yes |
| HPO | lr 0.001, batch 64 | 98.42% | 98.42% | 98.39% | 98.39% | +0.08 | +6.84 | yes |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop0 (129770 params) | 98.93% | 98.93% | 99.08% | 99.08% | +0.52 | +7.36 | yes |

Agent decisions:

1. optimize_topology chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. run_hpo chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. run_nas chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 98.93%, test 99.08%, installed.

### Seed 42 (run `496c1f88-7531-4a79-94af-cddd9b3706df`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 32,794 | 95.13% | 95.42% ± 2.35% | 96.21% |
| Topology sweep | completed | chain |  |  |  |  |  |
| Measurement | completed | chain | baseline | 32,794 | 95.24% | 95.56% ± 3.19% | 96.39% |
| NAS | completed |  | seed-baseline | 32,794 |  |  |  |
| Measurement | completed | chain | seed-baseline | 32,794 | 96.00% | 96.30% ± 1.69% | 96.46% |
| APG learned topology | completed | learned | seed-baseline | 32,794 | 97.97% | 98.21% ± 0.20% | 98.23% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 95.13% | 91.37% | 95.42% | 91.41% | – | – | – |
| Topology sweep | topology chain | 95.24% | 89.45% | 95.56% | 89.51% | +0.11 | +0.11 | yes |
| NAS | architecture seed-baseline (32794 params) | 96.00% | 92.12% | 96.30% | 92.67% | +0.76 | +0.87 | yes |
| APG learned topology | learned (APG) topology | 97.97% | 97.73% | 98.21% | 97.85% | +1.97 | +2.84 | – |

Agent decisions:

1. optimize_topology chosen by policy_random: Uniform random choice among 6 allowed search steps.
1. run_nas chosen by policy_random: Uniform random choice among 5 allowed search steps.
1. learn_topology chosen by policy_random: Uniform random choice among 4 allowed search steps.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: APG learned topology (worker6), global val 98.35%, test 98.56%, installed.
