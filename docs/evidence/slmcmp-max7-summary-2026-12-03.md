# Experiment 4: base vs fine-tuned supervisor SLM at 7 experiments (Dirichlet α = 0.5)

Fair campaign (`scripts/slm_compare_campaign.py --splits dirichlet_a05 --max-experiments 7`), finished 2026-12-03.
Every step is measured at the dataset's equal budget and kept or reverted. Seeds 17, 42 and 2026.
Base SLM: `qwen3.5:4b`; fine-tuned SLM: `qwen3.5-dfl:4b`. Best-model test accuracy (%), mean ± population std over seeds.

| Dataset | Rounds × epochs | Base baseline | Base best | Fine-tuned baseline | Fine-tuned best | Paired diff per seed (17 / 42 / 2026) |
|---|---|---|---|---|---|---|
| MNIST | 5×3 | 94.15 ± 2.27 | 96.20 ± 0.65 | 94.31 ± 1.97 | 97.35 ± 1.20 | +2.51 / +0.94 / +0.02 |
| Fashion-MNIST | 10×5 | 78.43 ± 2.17 | 87.51 ± 1.57 | 78.79 ± 2.85 | 89.18 ± 1.41 | +5.39 / +0.01 / -0.39 |
| FEMNIST | 15×5 | 69.57 ± 0.59 | 82.64 ± 0.98 | 69.82 ± 0.48 | 82.44 ± 1.17 | +0.02 / -0.15 / -0.47 |
| CIFAR-10 | 20×5 | 69.39 ± 0.79 | 84.10 ± 1.06 | 69.78 ± 0.67 | 84.12 ± 0.68 | +0.59 / -0.41 / -0.12 |

**Paired over all 12 seed pairs:** fine-tuned − base = +0.66 ± 1.70 points (sample std), fine-tuned better in 7 of 12, t(11) = 1.35, two-sided p = 0.20. Not significant.

Reading: the fine-tuned SLM starts every run with the topology step and never had a measured step reverted (0 of 36 vs. 6 of 36 for the base SLM).
Most of the gap comes from seed 17 on MNIST (+2.5) and Fashion-MNIST (+5.4), where the base SLM's three steps never reached the mesh topology.
On FEMNIST and CIFAR-10 the base SLM reached the mesh in its second step every time, so the two arms tie.

Per-arm reports: `slmcmp-<dataset>-dirichlet_a05-<base|tuned>-max7.md`.
