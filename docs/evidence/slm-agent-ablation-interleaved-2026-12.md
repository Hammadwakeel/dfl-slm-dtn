# Leave-one-out ablation of the SLM Agent (direct configuration)

Generated 2026-12-10 11:08 UTC by `scripts/ablation_campaign.py`.

For every finished fair run, the final configuration (after keep-or-revert) is retrained
with the baseline's budget (MNIST 5 rounds x 3 local epochs, Fashion-MNIST 10 rounds x 5 local epochs, FEMNIST 15 rounds x 5 local epochs; same seed and initial weights), once
as it is and once without each component the run kept. A component's contribution is the
test accuracy of the full configuration minus that of the configuration without it, so it
does not depend on the order in which the SLM ran the steps. Values are mean ± std over the
seeds that kept the component (n). Accuracy is the mean over the 8 workers on the test split.

## Contribution of each component (test accuracy points, full minus without)

| Dataset | α | Full (%) | Large model (n) | Mesh (n) | Int8 (n) | Lr and batch (n) | Aggregation (n) | Sync (n) |
|---|---|---|---|---|---|---|---|---|
| MNIST | 0.5 | 99.08 ± 0.09 | +0.27 ± 0.08 (3) | +2.75 ± 2.07 (3) | +0.10 ± 0.09 (3) | +0.04 ± 0.01 (2) | – (0) | – (0) |
| Fashion-MNIST | 0.5 | 90.24 ± 0.33 | +3.22 ± 0.80 (3) | +6.20 ± 0.74 (3) | -0.33 ± 0.11 (3) | -0.40 ± 0.41 (3) | – (0) | – (0) |
| FEMNIST | 0.5 | 82.83 ± 0.93 | +3.53 ± 1.17 (3) | +7.84 ± 0.69 (3) | -0.11 ± 0.34 (3) | -0.20 ± 0.55 (2) | – (0) | – (0) |

## Repeatability

The baseline and the full configuration are each trained twice: once in the campaign and
once here, with the same seed. The difference is run-to-run noise on the real cluster
(thread scheduling, network timing and semi-synchronous deadlines are not deterministic).

| Dataset | α | Seed | Baseline test: campaign / repeat | Full test: campaign / repeat |
|---|---|---|---|---|
| MNIST | 0.5 | 17 | 91.87 / 90.69 | 98.92 / 98.98 |
| MNIST | 0.5 | 42 | 95.19 / 94.26 | 99.11 / 99.16 |
| MNIST | 0.5 | 2026 | 96.26 / 95.74 | 99.07 / 99.10 |
| Fashion-MNIST | 0.5 | 17 | 78.77 / 79.05 | 90.79 / 90.36 |
| Fashion-MNIST | 0.5 | 42 | 75.17 / 76.15 | 90.45 / 89.86 |
| Fashion-MNIST | 0.5 | 2026 | 79.17 / 80.80 | 90.31 / 90.50 |
| FEMNIST | 0.5 | 17 | 69.98 / 70.61 | 83.48 / 83.14 |
| FEMNIST | 0.5 | 42 | 67.88 / 69.52 | 83.42 / 83.57 |
| FEMNIST | 0.5 | 2026 | 68.26 / 68.24 | 81.92 / 81.79 |

## Per run

| Dataset | α | Seed | Final configuration | Baseline | Full | without large model | without mesh | without int8 | without lr and batch | without aggregation | without sync |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MNIST | 0.5 | 17 | large-cnn3-lr3x-bs64, lr 0.003, batch 64, mesh, fedavg, semi_sync | 90.69 | 98.98 | 98.74 | 93.85 | 98.79 | 98.94 | – | – |
| MNIST | 0.5 | 42 | large-cnn3-lr3x-bs64, lr 0.003, batch 64, mesh, fedavg, semi_sync | 94.26 | 99.16 | 98.93 | 97.47 | 99.05 | 99.12 | – | – |
| MNIST | 0.5 | 2026 | large-cnn3-lr1x-bs32, lr 0.001, batch 32, mesh, fedavg, semi_sync | 95.74 | 99.10 | 98.74 | 97.67 | 99.10 | – | – | – |
| Fashion-MNIST | 0.5 | 17 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 79.05 | 90.36 | 86.97 | 84.88 | 90.66 | 91.19 | – | – |
| Fashion-MNIST | 0.5 | 42 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 76.15 | 89.86 | 85.95 | 82.89 | 90.32 | 90.22 | – | – |
| Fashion-MNIST | 0.5 | 2026 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 80.80 | 90.50 | 88.16 | 84.35 | 90.74 | 90.51 | – | – |
| FEMNIST | 0.5 | 17 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 70.61 | 83.14 | 79.23 | 76.01 | 83.17 | 82.95 | – | – |
| FEMNIST | 0.5 | 42 | large-cnn3-lr1x-bs32, lr 0.001, batch 32, mesh, fedavg, semi_sync | 69.52 | 83.57 | 81.35 | 75.06 | 83.39 | – | – | – |
| FEMNIST | 0.5 | 2026 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 68.24 | 81.79 | 77.32 | 73.90 | 82.27 | 82.37 | – | – |
