# Part N: SLM Agent vs. TPE over the same menu (alpha = 0.5)

Pre-registered in docs/ablation-adaptability-plan.md (bbdc63a). 18 runs interleaved, tag eqmenu-2026-12, code bbdc63a.
Both arms choose from the same space (model incl. the large CNN, topology, aggregation, sync, learning rate, batch
size), exchange int8 and deploy the best-validation trial. Gain in test points over the run's own initial model.

| Arm | Best test acc | Gain | Configs trained | Minutes | Fallbacks |
|---|---:|---:|---:|---:|---:|
| slm_direct | 90.89 | +10.53 | 2.00 | 17.2 | 0 |
| direct_tpe | 84.69 | +4.29 | 3.00 | 21.7 | 0 |

## Primary (single pre-registered comparison)

| Comparison (SLM Agent minus TPE) | Mean diff | 95% CI | p (t) | p (Wilcoxon) | SLM Agent ahead |
|---|---:|---|---:|---:|---:|
| Gain | +6.24 | [+3.49, +9.26] | 0.004 | 0.004 | 9/9 |

## Secondary

| Comparison (SLM Agent minus TPE) | Mean diff | 95% CI | p (t) | p (Wilcoxon) | SLM Agent ahead |
|---|---:|---|---:|---:|---:|
| Best test accuracy | +6.20 | [+3.33, +9.19] | 0.005 | 0.004 | 9/9 |
| Gain vs. mean of 4 SLM Agent runs (r1-r3, eqmenu) | +6.29 | [+3.42, +9.39] | 0.005 | 0.004 | 9/9 |
| Configurations trained | -1.00 | [-1.00, -1.00] | < 0.001 | 0.004 | 0/9 |
| Wall-clock minutes | -4.53 | [-6.14, -2.98] | < 0.001 | 0.004 | 0/9 |

## Cells

| Cell | SLM Agent acc | SLM Agent config | TPE acc | TPE config |
|---|---:|---|---:|---|
| fashion_mnist/17 | 90.79 | large, mesh, fedavg, semi_sync, lr x1.0, bs 32 | 84.45 | small, bidirectional_ring, metropolis, sync, lr x0.3, bs 32 |
| fashion_mnist/42 | 90.15 | large, mesh, fedavg, semi_sync, lr x1.0, bs 32 | 78.71 | small, chain, metropolis, semi_sync, lr x1.0, bs 64 |
| fashion_mnist/2026 | 90.71 | large, mesh, fedavg, semi_sync, lr x1.0, bs 64 | 81.13 | large, bidirectional_ring, trimmed_mean, async, lr x3.0, bs 64 |
| femnist/17 | 83.25 | large, mesh, fedavg, semi_sync, lr x3.0, bs 64 | 76.22 | large, bidirectional_ring, uniform, async, lr x1.0, bs 32 |
| femnist/42 | 83.24 | large, mesh, fedavg, semi_sync, lr x1.0, bs 32 | 79.19 | large, exponential, trimmed_mean, async, lr x0.3, bs 64 |
| femnist/2026 | 82.69 | large, mesh, fedavg, semi_sync, lr x1.0, bs 32 | 68.71 | small, directed_ring, fedavg, semi_sync, lr x1.0, bs 32 |
| mnist/17 | 98.93 | large, mesh, fedavg, semi_sync, lr x3.0, bs 64 | 98.31 | large, exponential, metropolis, sync, lr x3.0, bs 32 |
| mnist/42 | 99.10 | large, mesh, fedavg, semi_sync, lr x1.0, bs 64 | 98.27 | small, exponential, fedavg, semi_sync, lr x3.0, bs 64 |
| mnist/2026 | 99.11 | large, mesh, fedavg, semi_sync, lr x1.0, bs 64 | 97.20 | small, chain, fedavg, semi_sync, lr x1.0, bs 32 |
