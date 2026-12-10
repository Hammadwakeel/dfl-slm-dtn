# SLM Agent: Decision-maker ablation (part B)

Plan: `docs/ablation-adaptability-plan.md` rev 2 (fixed before data). Split `dirichlet_a05`, tag `interleaved-2026-12`; paired over 9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026); Holm over 2.

## Per-arm means (9 runs each)

| Arm | Gain (pts) | Test acc (%) | MNIST | Fashion-MNIST | FEMNIST | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLM Agent | 10.55 | 90.83 | 99.03 | 90.51 | 82.94 | 0.14 | 17.7 | 18.9 | 3.0 |
| Fixed configuration (no SLM) | 10.32 | 90.77 | 99.09 | 90.50 | 82.73 | 0.08 | 11.9 | 12.1 | 2.0 |
| Random configuration (no SLM) | 6.68 | 87.21 | 96.44 | 87.36 | 77.82 | 0.04 | 18.1 | 19.9 | 3.0 |

## Gain over own initial model (test points), primary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Random configuration (no SLM) | +3.87 | [+2.39, +5.49] | 9/9 | 4.62 | 0.002 | 0.003 | 0.004 | Yes |
| Fixed configuration (no SLM) | +0.23 | [-0.36, +0.78] | 6/9 | 0.74 | 0.482 | 0.482 | 0.652 | No |

## Best test accuracy (%), secondary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Random configuration (no SLM) | +3.62 | [+2.23, +5.32] | 9/9 | 4.29 | 0.003 | 0.005 | 0.004 | Yes |
| Fixed configuration (no SLM) | +0.05 | [-0.09, +0.22] | 4/9 | 0.67 | 0.520 | 0.520 | 0.910 | No |

## Cost (descriptive)

| SLM Agent vs. | Metric | SLM Agent | Other | Ratio | SLM Agent lower in | p (t) |
|---|---|---:|---:|---:|---:|---:|
| Random configuration (no SLM) | Data sent (GB) | 0.145 | 0.045 | 3.21× | 0/9 | < 0.001 |
| Random configuration (no SLM) | Wall-clock (min) | 17.668 | 18.122 | 0.97× | 5/9 | 0.655 |
| Random configuration (no SLM) | Peer wait (worker-min) | 18.887 | 19.917 | 0.95× | 6/9 | 0.563 |
| Fixed configuration (no SLM) | Data sent (GB) | 0.145 | 0.078 | 1.85× | 0/9 | < 0.001 |
| Fixed configuration (no SLM) | Wall-clock (min) | 17.668 | 11.870 | 1.49× | 0/9 | < 0.001 |
| Fixed configuration (no SLM) | Peer wait (worker-min) | 18.887 | 12.136 | 1.56× | 0/9 | 0.007 |

## Deployed configurations (topology, model size)

- SLM Agent: mesh, 129770 params ×6; mesh, 133150 params ×3
- Random configuration (no SLM): mesh, 32794 params ×2; chain, 32794 params ×1; exponential, 129770 params ×1; mesh, 129770 params ×1; directed_ring, 129770 params ×1; mesh, 35518 params ×1; exponential, 133150 params ×1; directed_ring, 133150 params ×1
- Fixed configuration (no SLM): mesh, 129770 params ×6; mesh, 133150 params ×3

Claim rule fixed before the data: a win is claimed only with a Holm-significant positive difference; otherwise "not detected". Every cell is reported.
