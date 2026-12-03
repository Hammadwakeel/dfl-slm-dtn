# Agentic end-to-end supervisor runs: FASHION_MNIST, 3 seeds

Generated 2026-12-03 20:56 UTC by `scripts/paper_campaign.py`.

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
| max_experiments | 16 |
| time_budget_minutes | 480 |
| dataset_split | dirichlet_a01 |
| rounds | 10 |
| local_epochs | 5 |
| measure_each_step | True |

## Summary over seeds

| Metric | Mean ± std over seeds |
|---|---|
| Baseline test accuracy | 41.22% ± 4.50 |
| Best model test accuracy | 73.80% ± 6.44 |
| Pruned model test accuracy | n/a |
| Model installed on the workers at the end (test) | 73.80% ± 6.44 |
| Target met (seeds) | 0 / 3 |

## Per seed

| Seed | Status | Baseline test | Best step | Topology | Params | Best test | Pruned test (params) | SLM / rule / fallback decisions | Wall time |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | completed | 35.21% | Measurement | mesh | 51,754 | 70.52% ± 0.00% | n/a | 6 / 1 / 0 | 1.86 h |
| 17 | completed | 42.40% | Measurement | mesh | 129,770 | 82.80% ± 0.00% | n/a | 6 / 1 / 0 | 1.79 h |
| 42 | completed | 46.04% | Measurement | mesh | 105,290 | 68.09% ± 0.00% | n/a | 6 / 1 / 0 | 1.77 h |

### Seed 2026 (run `346593dc-61a1-4793-9168-861d4df4cdef`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 35.18% | 35.21% ± 15.05% | 70.20% |
| NAS | completed |  | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 49.04% | 49.27% ± 14.18% | 79.66% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 53.81% | 53.52% ± 12.69% | 81.26% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 48.06% | 47.95% ± 15.18% | 66.80% |
| HPO | completed |  | hpo-adam-lr3e-4-bs64 | 51,754 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs64 | 51,754 | 48.09% | 47.90% ± 16.19% | 82.69% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 70.73% | 70.52% ± 0.00% | 69.08% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k3-conv-h64-drop0 | 51,754 | 58.65% | 58.37% ± 4.60% | 81.16% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 35.18% | 11.08% | 35.21% | 11.31% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k3-conv-h64-drop0 (51754 params) | 49.04% | 29.95% | 49.27% | 30.17% | +13.86 | +13.86 | yes |
| Aggregation sweep | aggregation trimmed_mean | 53.81% | 29.63% | 53.52% | 29.52% | +4.77 | +18.63 | yes |
| Synchronization sweep | sync semi_sync | 48.06% | 27.95% | 47.95% | 27.85% | -5.75 | +12.88 | no (reverted) |
| HPO | lr 0.0003, batch 64 | 48.09% | 23.45% | 47.90% | 23.08% | +0.03 | +12.91 | no (reverted) |
| Topology sweep | topology mesh | 70.73% | 70.73% | 70.52% | 70.52% | +22.65 | +35.55 | yes |
| APG learned topology | learned (APG) topology | 58.65% | 52.85% | 58.37% | 52.46% | -12.08 | +23.48 | – |

Agent decisions:

1. run_nas chosen by slm: The baseline model is too small with only 0.351792 validation accuracy; NAS will find a better architecture for this non-IID dataset.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to minimize waiting on slow peers and improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size on each worker's data to improve validation accuracy from 0.538 toward target 0.995.
1. optimize_topology chosen by slm: Improve validation accuracy from 0.48 to target 0.995 with 7 experiments and 400 minutes remaining on non-IID fashion_mnist data.
1. learn_topology chosen by slm: Improve mesh topology performance by learning from measured peer-model losses and waiting times on real workers, which is useful for non-IID data like fashion_mnist with slow peer learning.
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 70.73%, test 70.52%, installed.

### Seed 17 (run `50f911d0-e7c2-4f5e-8447-80a6e264cc4d`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 42.85% | 42.40% ± 8.42% | 73.07% |
| NAS | completed |  | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 |  |  |  |
| Measurement | completed | directed_ring | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 50.96% | 50.60% ± 7.14% | 74.78% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 83.17% | 82.80% ± 0.00% | 83.91% |
| Aggregation sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 82.77% | 82.16% ± 0.00% | 85.10% |
| HPO | completed |  | hpo-adam-lr3e-3-bs64 | 129,770 |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-3-bs64 | 129,770 | 81.93% | 81.02% ± 0.00% | 84.74% |
| Synchronization sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 82.85% | 82.21% ± 0.00% | 86.02% |
| APG learned topology | completed | learned | nas-d3-w16x64x64-k5-conv-h0-drop35 | 129,770 | 64.13% | 63.75% ± 5.96% | 87.05% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 42.85% | 31.57% | 42.40% | 30.95% | – | – | – |
| NAS | architecture nas-d3-w16x64x64-k5-conv-h0-drop35 (129770 params) | 50.96% | 40.08% | 50.60% | 39.97% | +8.11 | +8.11 | yes |
| Topology sweep | topology mesh | 83.17% | 83.17% | 82.80% | 82.80% | +32.20 | +40.32 | yes |
| Aggregation sweep | aggregation trimmed_mean | 82.77% | 82.77% | 82.16% | 82.16% | -0.40 | +39.92 | yes |
| HPO | lr 0.003, batch 64 | 81.93% | 81.93% | 81.02% | 81.02% | -0.83 | +39.08 | no (reverted) |
| Synchronization sweep | sync sync | 82.85% | 82.85% | 82.21% | 82.21% | +0.92 | +40.00 | yes |
| APG learned topology | learned (APG) topology | 64.13% | 58.58% | 63.75% | 58.21% | -18.72 | +21.28 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small with only 0.4285 validation accuracy; need to search for a better architecture on worker data before further optimization.
1. optimize_topology chosen by slm: Improve peer-to-peer topology for non-IID fashion_mnist data to boost validation accuracy toward 0.995 target
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) for mesh topology to improve validation accuracy toward 0.995 target.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Select best synchronization mode to improve validation accuracy given slow peers in mesh topology with trimmed mean aggregation.
1. learn_topology chosen by slm: The current mesh topology is underperforming (0.8316 accuracy vs 0.995 target). Learning a new topology from measured peer-model losses and waiting times on real workers may find a more efficient communication structure to improve convergence speed and final accuracy wi
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 83.17%, test 82.80%, installed.

### Seed 42 (run `f78ed34a-ce49-46c0-98b9-08dfd669556b`)

| Step | Status | Topology | Architecture | Params | Global val | Global test | Worker-reported |
|---|---|---|---|---|---|---|---|
| Baseline | completed | directed_ring | baseline | 28,810 | 46.23% | 46.04% ± 10.07% | 47.06% |
| NAS | completed |  | nas-d2-w64x64-k5-conv-h0-drop0 | 105,290 |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h0-drop0 | 105,290 | 46.99% | 47.23% ± 6.82% | 67.24% |
| Aggregation sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h0-drop0 | 105,290 | 49.32% | 49.36% ± 9.15% | 74.08% |
| Synchronization sweep | completed | directed_ring |  |  |  |  |  |
| Measurement | completed | directed_ring | nas-d2-w64x64-k5-conv-h0-drop0 | 105,290 | 46.25% | 46.16% ± 8.54% | 93.64% |
| HPO | completed |  | hpo-adam-lr3e-4-bs32 | 105,290 |  |  |  |
| Measurement | completed | directed_ring | hpo-adam-lr3e-4-bs32 | 105,290 | 49.84% | 49.97% ± 9.46% | 78.48% |
| Topology sweep | completed | mesh |  |  |  |  |  |
| Measurement | completed | mesh | hpo-adam-lr3e-4-bs32 | 105,290 | 68.00% | 68.09% ± 0.00% | 73.76% |
| APG learned topology | completed | learned | hpo-adam-lr3e-4-bs32 | 105,290 | 59.67% | 60.08% ± 5.13% | 81.52% |

Step impact (every trained model uses the baseline's rounds x epochs):

| After | Config change | Val | Weakest (val) | Test | Weakest (test) | Δ val vs previous | Δ val vs baseline | Kept |
|---|---|---|---|---|---|---|---|---|
| Baseline | directed_ring, fedavg, semi_sync | 46.23% | 26.60% | 46.04% | 26.80% | – | – | – |
| NAS | architecture nas-d2-w64x64-k5-conv-h0-drop0 (105290 params) | 46.99% | 35.47% | 47.23% | 35.58% | +0.76 | +0.76 | yes |
| Aggregation sweep | aggregation uniform | 49.32% | 37.57% | 49.36% | 38.75% | +2.33 | +3.09 | yes |
| Synchronization sweep | sync async | 46.25% | 32.75% | 46.16% | 32.63% | -3.07 | +0.01 | no (reverted) |
| HPO | lr 0.0003, batch 32 | 49.84% | 34.02% | 49.97% | 34.76% | +3.59 | +3.60 | yes |
| Topology sweep | topology mesh | 68.00% | 68.00% | 68.09% | 68.09% | +18.16 | +21.77 | yes |
| APG learned topology | learned (APG) topology | 59.67% | 47.98% | 60.08% | 48.06% | -8.33 | +13.44 | – |

Agent decisions:

1. run_nas chosen by slm: Baseline model is too small with only 0.462 validation accuracy; need to search for a better architecture on worker data before further optimization.
1. optimize_aggregation chosen by slm: Workers' models may disagree on non-IID fashion_mnist data; need to find best aggregation rule (fedavg, uniform, metropolis, trimmed_mean) with current directed_ring topology to improve validation accuracy toward 0.995 target.
1. optimize_sync chosen by slm: Workers may be waiting for slow peers; optimize synchronization mode to improve convergence on non-IID fashion_mnist data.
1. run_hpo chosen by slm: Tune learning rate and batch size on worker data to improve validation accuracy from 0.493 before final rounds.
1. optimize_topology chosen by slm: Current validation accuracy is 0.498, far from target 0.995. Need to improve topology selection for non-IID data on fashion_mnist with remaining experiments.
1. learn_topology chosen by slm: The current mesh topology achieved 0.68 accuracy, but the target is 0.995. Learning a new peer-to-peer topology from measured losses and waiting times on real workers may improve performance, especially given the non-IID Dirichlet data where peers learn slowly. This ste
1. finish_workflow chosen by rule: No further step is available.

Model left on every worker: Measurement (worker1), global val 68.00%, test 68.09%, installed.
