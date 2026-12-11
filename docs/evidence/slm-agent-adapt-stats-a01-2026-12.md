# SLM Agent: Adaptability at alpha = 0.1 (part C)

Plan: `docs/ablation-adaptability-plan.md` rev 2 (fixed before data). Split `dirichlet_a01`, tag `adapt-2026-12`; paired over 9 cells (MNIST, Fashion-MNIST, FEMNIST × seeds 17 / 42 / 2026); Holm over 2.

## Per-arm means (9 runs each)

| Arm | Gain (pts) | Test acc (%) | MNIST | Fashion-MNIST | FEMNIST | Data sent (GB) | Wall-clock (min) | Peer wait (worker-min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLM Agent | 35.11 | 79.67 | 87.91 | 78.40 | 72.71 | 0.14 | 19.9 | 36.4 | 3.0 |
| Complete graph | 28.23 | 72.82 | 85.66 | 67.28 | 65.53 | 0.22 | 27.7 | 68.1 | 4.0 |
| FL-MAESTRO LLM agents | 23.13 | 67.81 | 88.87 | 50.15 | 64.42 | 0.20 | 31.9 | 57.6 | 4.0 |

## Gain over own initial model (test points), primary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +6.88 | [+3.40, +10.90] | 8/9 | 3.41 | 0.009 | 0.018 | 0.008 | Yes |
| FL-MAESTRO LLM agents | +11.98 | [+4.17, +20.96] | 7/9 | 2.66 | 0.029 | 0.029 | 0.020 | Yes |

## Best test accuracy (%), secondary

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +6.85 | [+2.74, +11.46] | 8/9 | 2.92 | 0.019 | 0.038 | 0.020 | Yes |
| FL-MAESTRO LLM agents | +11.86 | [+3.55, +21.34] | 7/9 | 2.47 | 0.039 | 0.039 | 0.039 | Yes |

## Cost (descriptive)

| SLM Agent vs. | Metric | SLM Agent | Other | Ratio | SLM Agent lower in | p (t) |
|---|---|---:|---:|---:|---:|---:|
| Complete graph | Data sent (GB) | 0.145 | 0.221 | 0.66× | 9/9 | < 0.001 |
| Complete graph | Wall-clock (min) | 19.934 | 27.672 | 0.72× | 9/9 | < 0.001 |
| Complete graph | Peer wait (worker-min) | 36.355 | 68.143 | 0.53× | 9/9 | < 0.001 |
| FL-MAESTRO LLM agents | Data sent (GB) | 0.145 | 0.201 | 0.72× | 7/9 | 0.038 |
| FL-MAESTRO LLM agents | Wall-clock (min) | 19.934 | 31.904 | 0.62× | 9/9 | < 0.001 |
| FL-MAESTRO LLM agents | Peer wait (worker-min) | 36.355 | 57.627 | 0.63× | 9/9 | 0.007 |

## Deployed configurations (topology, model size)

- SLM Agent: mesh, 129770 params ×6; mesh, 133150 params ×3
- Complete graph: mesh, 32794 params ×3; mesh, 28810 params ×3; mesh, 35518 params ×3
- FL-MAESTRO LLM agents: mesh, 32794 params ×3; mesh, 35518 params ×3; bidirectional_ring, 28810 params ×1; mesh, 28810 params ×1; star, 28810 params ×1

Claim rule fixed before the data: a win is claimed only with a Holm-significant positive difference; otherwise "not detected". Every cell is reported.
