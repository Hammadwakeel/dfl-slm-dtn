# Leave-one-out ablation of the SLM Agent (direct configuration)

Generated 2026-12-30 06:13 UTC by `scripts/ablation_campaign.py`.

For every finished fair run, the final configuration (after keep-or-revert) is retrained
with the baseline's budget (UCI HAR 10 rounds x 5 local epochs, GTSRB 15 rounds x 5 local epochs; same seed and initial weights), once
as it is and once without each component the run kept. A component's contribution is the
test accuracy of the full configuration minus that of the configuration without it, so it
does not depend on the order in which the SLM ran the steps. Values are mean ± std over the
seeds that kept the component (n). Accuracy is the mean over the 8 workers on the test split.

## Contribution of each component (test accuracy points, full minus without)

| Dataset | α | Full (%) | Large model (n) | Mesh (n) | Int8 (n) | Lr and batch (n) | Aggregation (n) | Sync (n) |
|---|---|---|---|---|---|---|---|---|
| UCI HAR | 0.5 | 90.68 ± 0.46 | +1.09 ± 1.90 (3) | +4.03 ± 1.80 (3) | -0.05 ± 0.42 (3) | -0.87 ± 0.61 (2) | – (0) | – (0) |
| GTSRB | 0.5 | 97.40 ± 0.15 | +5.10 ± 0.80 (3) | +3.40 ± 0.88 (3) | -0.01 ± 0.56 (3) | -0.07 (1) | – (0) | – (0) |

## Repeatability

The baseline and the full configuration are each trained twice: once in the campaign and
once here, with the same seed. The difference is run-to-run noise on the real cluster
(thread scheduling, network timing and semi-synchronous deadlines are not deterministic).

| Dataset | α | Seed | Baseline test: campaign / repeat | Full test: campaign / repeat |
|---|---|---|---|---|
| UCI HAR | 0.5 | 17 | 85.81 / 85.29 | 90.72 / 90.30 |
| UCI HAR | 0.5 | 42 | 89.15 / 88.99 | 89.93 / 90.54 |
| UCI HAR | 0.5 | 2026 | 85.80 / 86.06 | 90.69 / 91.19 |
| GTSRB | 0.5 | 17 | 81.05 / 81.69 | 97.24 / 97.54 |
| GTSRB | 0.5 | 42 | 82.67 / 81.85 | 97.12 / 97.24 |
| GTSRB | 0.5 | 2026 | 82.60 / 83.09 | 97.58 / 97.43 |

## Per run

| Dataset | α | Seed | Final configuration | Baseline | Full | without large model | without mesh | without int8 | without lr and batch | without aggregation | without sync |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UCI HAR | 0.5 | 17 | large-cnn3-lr3x-bs64, lr 0.003, batch 64, mesh, fedavg, semi_sync | 85.29 | 90.30 | 88.89 | 84.40 | 90.80 | 90.74 | – | – |
| UCI HAR | 0.5 | 42 | large-cnn3-lr1x-bs32, lr 0.001, batch 32, mesh, fedavg, semi_sync | 88.99 | 90.54 | 91.50 | 88.24 | 90.23 | – | – | – |
| UCI HAR | 0.5 | 2026 | large-cnn3-lr1x-bs64, lr 0.001, batch 64, mesh, fedavg, semi_sync | 86.06 | 91.19 | 88.39 | 87.30 | 91.14 | 92.50 | – | – |
| GTSRB | 0.5 | 17 | large-cnn3-lr1x-bs32, lr 0.001, batch 32, mesh, fedavg, semi_sync | 81.69 | 97.54 | 92.06 | 94.18 | 96.90 | – | – | – |
| GTSRB | 0.5 | 42 | large-cnn3-lr1x-bs32, lr 0.001, batch 32, mesh, fedavg, semi_sync | 81.85 | 97.24 | 93.07 | 94.70 | 97.55 | – | – | – |
| GTSRB | 0.5 | 2026 | large-cnn3-lr3x-bs32, lr 0.003, batch 32, mesh, fedavg, semi_sync | 83.09 | 97.43 | 91.78 | 93.12 | 97.79 | 97.50 | – | – |
