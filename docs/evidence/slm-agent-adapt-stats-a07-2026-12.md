# SLM Agent: Weaker non-IID data at alpha = 0.7 (part I)

Plan: `docs/ablation-adaptability-plan.md` rev 2 (fixed before data). Split `dirichlet_a07`, tag `adapt-2026-12`; paired over 9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026); Holm over 3.

## Per-arm means (9 runs each)

| Arm | Gain (pts) | Test acc (%) | MNIST | Fashion-MNIST | FEMNIST | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLM Agent | 8.18 | 90.89 | 99.20 | 90.41 | 83.07 | 0.12 | 17.7 | 15.9 | 3.0 |
| FL-MAESTRO LLM agents | 7.50 | 89.38 | 98.29 | 88.15 | 81.70 | 0.18 | 27.0 | 24.6 | 4.0 |
| Complete graph | 6.98 | 89.75 | 98.71 | 88.70 | 81.84 | 0.22 | 22.2 | 26.9 | 4.0 |
| Random configuration (no SLM) | 3.81 | 86.74 | 96.75 | 83.03 | 80.44 | 0.04 | 16.8 | 16.2 | 3.0 |

## Gain over own initial model (test points), primary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +1.20 | [+0.56, +1.91] | 9/9 | 3.30 | 0.011 | 0.026 | 0.004 | Yes |
| FL-MAESTRO LLM agents | +0.68 | [+0.04, +1.22] | 8/9 | 2.14 | 0.065 | 0.065 | 0.074 | No |
| Random configuration (no SLM) | +4.37 | [+2.13, +6.84] | 9/9 | 3.46 | 0.009 | 0.026 | 0.004 | Yes |

## Best test accuracy (%), secondary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +1.14 | [+0.74, +1.53] | 9/9 | 5.28 | < 0.001 | 0.002 | 0.004 | Yes |
| FL-MAESTRO LLM agents | +1.51 | [+0.81, +2.26] | 9/9 | 3.80 | 0.005 | 0.011 | 0.004 | Yes |
| Random configuration (no SLM) | +4.15 | [+2.04, +6.28] | 8/9 | 3.65 | 0.006 | 0.011 | 0.008 | Yes |

## Cost (descriptive)

| SLM Agent vs. | Metric | SLM Agent | Other | Ratio | SLM Agent lower in | p (t) |
|---|---|---:|---:|---:|---:|---:|
| Complete graph | Data sent (GB) | 0.118 | 0.221 | 0.53× | 9/9 | 0.011 |
| Complete graph | Wall-clock (min) | 17.697 | 22.196 | 0.80× | 8/9 | < 0.001 |
| Complete graph | Peer wait (worker-min) | 15.883 | 26.918 | 0.59× | 9/9 | < 0.001 |
| FL-MAESTRO LLM agents | Data sent (GB) | 0.118 | 0.185 | 0.64× | 7/9 | 0.083 |
| FL-MAESTRO LLM agents | Wall-clock (min) | 17.697 | 26.974 | 0.66× | 9/9 | < 0.001 |
| FL-MAESTRO LLM agents | Peer wait (worker-min) | 15.883 | 24.560 | 0.65× | 9/9 | 0.007 |
| Random configuration (no SLM) | Data sent (GB) | 0.118 | 0.042 | 2.83× | 1/9 | 0.001 |
| Random configuration (no SLM) | Wall-clock (min) | 17.697 | 16.845 | 1.05× | 3/9 | 0.174 |
| Random configuration (no SLM) | Peer wait (worker-min) | 15.883 | 16.176 | 0.98× | 5/9 | 0.813 |

## Deployed configurations (topology, model size)

- SLM Agent: mesh, 129770 params ×6; mesh, 133150 params ×2; mesh, 35518 params ×1
- Complete graph: mesh, 32794 params ×3; mesh, 28810 params ×3; mesh, 35518 params ×3
- FL-MAESTRO LLM agents: mesh, 28810 params ×3; mesh, 35518 params ×3; mesh, 32794 params ×2; star, 32794 params ×1
- Random configuration (no SLM): exponential, 129770 params ×2; chain, 28810 params ×2; directed_ring, 32794 params ×1; exponential, 28810 params ×1; mesh, 133150 params ×1; bidirectional_ring, 133150 params ×1; mesh, 35518 params ×1

Claim rule fixed before the data: a win is claimed only with a Holm-significant positive difference; otherwise "not detected". Every cell is reported.
