# SLM Agent: Decision-maker ablation at alpha = 0.1 (part D)

Plan: `docs/ablation-adaptability-plan.md` rev 2 (fixed before data). Split `dirichlet_a01`, tag `adapt-2026-12`; paired over 9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026); Holm over 2.

## Per-arm means (9 runs each)

| Arm | Gain (pts) | Test acc (%) | MNIST | Fashion-MNIST | FEMNIST | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed configuration (no SLM) | 36.27 | 80.07 | 88.28 | 79.42 | 72.51 | 0.08 | 13.8 | 24.6 | 2.0 |
| SLM Agent | 35.11 | 79.67 | 87.91 | 78.40 | 72.71 | 0.14 | 19.9 | 36.4 | 3.0 |
| Random configuration (no SLM) | 16.55 | 61.41 | 72.66 | 62.32 | 49.23 | 0.05 | 22.6 | 36.1 | 3.0 |

## Gain over own initial model (test points), primary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Random configuration (no SLM) | +18.56 | [+10.56, +26.23] | 8/9 | 4.25 | 0.003 | 0.006 | 0.008 | Yes |
| Fixed configuration (no SLM) | -1.16 | [-2.97, +0.55] | 3/9 | -1.21 | 0.262 | 0.262 | 0.496 | No |

## Best test accuracy (%), secondary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Random configuration (no SLM) | +18.26 | [+10.45, +25.87] | 8/9 | 4.25 | 0.003 | 0.006 | 0.008 | Yes |
| Fixed configuration (no SLM) | -0.40 | [-2.11, +1.08] | 4/9 | -0.46 | 0.660 | 0.660 | 0.910 | No |

## Cost (descriptive)

| SLM Agent vs. | Metric | SLM Agent | Other | Ratio | SLM Agent lower in | p (t) |
|---|---|---:|---:|---:|---:|---:|
| Random configuration (no SLM) | Data sent (GB) | 0.145 | 0.049 | 2.94× | 0/9 | < 0.001 |
| Random configuration (no SLM) | Wall-clock (min) | 19.934 | 22.626 | 0.88× | 7/9 | 0.041 |
| Random configuration (no SLM) | Peer wait (worker-min) | 36.355 | 36.111 | 1.01× | 4/9 | 0.957 |
| Fixed configuration (no SLM) | Data sent (GB) | 0.145 | 0.078 | 1.85× | 0/9 | < 0.001 |
| Fixed configuration (no SLM) | Wall-clock (min) | 19.934 | 13.775 | 1.45× | 0/9 | < 0.001 |
| Fixed configuration (no SLM) | Peer wait (worker-min) | 36.355 | 24.579 | 1.48× | 0/9 | 0.013 |

## Deployed configurations (topology, model size)

- SLM Agent: mesh, 129770 params ×6; mesh, 133150 params ×3
- Random configuration (no SLM): mesh, 129770 params ×2; directed_ring, 129770 params ×2; directed_ring, 32794 params ×1; mesh, 32794 params ×1; bidirectional_ring, 133150 params ×1; mesh, 133150 params ×1; directed_ring, 133150 params ×1
- Fixed configuration (no SLM): mesh, 129770 params ×6; mesh, 133150 params ×3

Claim rule fixed before the data: a win is claimed only with a Holm-significant positive difference; otherwise "not detected". Every cell is reported.
