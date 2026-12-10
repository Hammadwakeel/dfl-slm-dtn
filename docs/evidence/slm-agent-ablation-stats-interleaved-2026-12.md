# SLM Agent component ablation: statistics

Source: `slm-agent-ablation-interleaved-2026-12.json` (9 runs, Dirichlet α=0.5, seeds 17/42/2026). Plan: `docs/ablation-adaptability-plan.md` rev 2, part A.
Contribution = test accuracy of the deployed configuration (`full`) minus test accuracy without the component (points).
Run-to-run noise (|full − SLM Agent campaign run|): mean 0.22 points.

## Accuracy contribution of each component

| Component removed | n | Mean (pts) | 95% bootstrap CI | MNIST | Fashion-MNIST | FEMNIST | Positive | p (t) | p (Holm) | p (Wilcoxon) | Significant | Within noise |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| without large model | 9 | +2.34 | [+1.29, +3.38] | +0.27 | +3.22 | +3.53 | 9/9 | 0.003 | 0.010 | 0.004 | Yes | No |
| without mesh | 9 | +5.60 | [+3.96, +7.03] | +2.75 | +6.20 | +7.84 | 9/9 | < 0.001 | < 0.001 | 0.004 | Yes | No |
| without int8 | 9 | -0.11 | [-0.28, +0.05] | +0.10 | -0.33 | -0.11 | 4/9 | 0.231 | 0.367 | 0.301 | No | Yes |
| without lr and batch | 7 | -0.22 | [-0.49, +0.03] | +0.04 | -0.40 | -0.20 | 3/7 | 0.183 | 0.367 | 0.469 | No | Yes |

## Cost of int8 exchange and mesh topology (full vs. without)

| Component removed | Metric | Full | Without | Full / without | Full lower in | p (t) |
|---|---|---:|---:|---:|---:|---:|
| without int8 | MB sent per worker per round | 0.838 | 3.426 | 0.24× | 9/9 | < 0.001 |
| without int8 | Data sent (GB, whole training) | 0.067 | 0.275 | 0.24× | 9/9 | < 0.001 |
| without int8 | Round time (s) | 16.203 | 16.833 | 0.96× | 6/9 | 0.061 |
| without int8 | Training time (min) | 2.792 | 2.941 | 0.95× | 6/9 | 0.067 |
| without int8 | Peer waiting (worker-min) | 5.532 | 4.493 | 1.23× | 0/9 | 0.010 |
| without mesh | MB sent per worker per round | 0.838 | 0.120 | 7.00× | 0/9 | < 0.001 |
| without mesh | Data sent (GB, whole training) | 0.067 | 0.010 | 6.99× | 0/9 | < 0.001 |
| without mesh | Round time (s) | 16.203 | 14.141 | 1.15× | 0/9 | < 0.001 |
| without mesh | Training time (min) | 2.792 | 2.455 | 1.14× | 0/9 | < 0.001 |
| without mesh | Peer waiting (worker-min) | 5.532 | 3.920 | 1.41× | 0/9 | 0.002 |

## Per cell (test accuracy, %)

| Cell | Baseline | Full | Campaign run | −large model | −mesh | −int8 | −lr and batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist/17 | 79.05 | 90.36 | 90.79 | +3.40 | +5.49 | -0.30 | -0.82 |
| fashion_mnist/2026 | 80.80 | 90.50 | 90.31 | +2.34 | +6.15 | -0.24 | -0.01 |
| fashion_mnist/42 | 76.15 | 89.86 | 90.45 | +3.91 | +6.97 | -0.46 | -0.36 |
| femnist/17 | 70.61 | 83.14 | 83.48 | +3.91 | +7.13 | -0.02 | +0.19 |
| femnist/2026 | 68.24 | 81.79 | 81.92 | +4.47 | +7.89 | -0.48 | -0.59 |
| femnist/42 | 69.52 | 83.57 | 83.42 | +2.22 | +8.51 | +0.18 | – |
| mnist/17 | 90.69 | 98.98 | 98.92 | +0.24 | +5.13 | +0.19 | +0.05 |
| mnist/2026 | 95.74 | 99.10 | 99.07 | +0.36 | +1.43 | +0.00 | – |
| mnist/42 | 94.26 | 99.16 | 99.11 | +0.22 | +1.68 | +0.10 | +0.03 |

Rules fixed before the data: a component "contributes" only with a Holm-significant positive mean; a mean below the run-to-run noise is "within noise". Every cell is reported.
