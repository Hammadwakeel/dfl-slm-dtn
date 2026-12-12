# SLM Agent: CIFAR-10 generalization (part E)

Plan: `docs/ablation-adaptability-plan.md`, addition E (fixed before data). CIFAR-10, split `dirichlet_a05`, tag `interleaved-2026-12`, 20 rounds × 5 epochs. Seeds analysed (all three arms completed): [17, 42, 2026]. Descriptive only: n ≤ 3, no significance test.

## Per-arm (mean ± SD over seeds)

| Arm | Test acc (%) | Initial (%) | Gain (pts) | Data sent (GB) | Wall-clock (min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|
| SLM Agent | 76.23 ± 0.61 | 69.15 ± 1.02 | 7.07 ± 1.14 | 0.45 | 137.4 | 3.0 |
| Random configuration (no SLM) | 70.02 ± 2.15 | 68.74 ± 0.35 | 1.28 ± 2.22 | 0.31 | 143.6 | 3.0 |
| Fixed configuration (no SLM, hindsight) | 77.10 ± 0.49 | 68.85 ± 0.55 | 8.25 ± 0.38 | 0.33 | 63.9 | 2.0 |

## Per seed: best test accuracy (%) and gain (pts)

| Seed | SLM Agent acc | gain | Random configuration (no SLM) acc | gain | Fixed configuration (no SLM, hindsight) acc | gain |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 75.60 | +6.01 | 69.13 | +0.00 | 76.79 | +7.84 |
| 42 | 76.82 | +6.94 | 72.47 | +3.85 | 77.67 | +8.33 |
| 2026 | 76.27 | +8.27 | 68.46 | +0.00 | 76.84 | +8.58 |

## Paired differences, SLM Agent minus other (per seed; mean)

| vs. | Metric | seed 17 | seed 42 | seed 2026 | Mean | SLM Agent ahead |
|---|---|---:|---:|---:|---:|---:|
| Random configuration (no SLM) | Test acc (pts) | +6.47 | +4.35 | +7.80 | +6.21 | 3/3 |
| Random configuration (no SLM) | Gain (pts) | +6.01 | +3.09 | +8.27 | +5.79 | 3/3 |
| Fixed configuration (no SLM, hindsight) | Test acc (pts) | -1.19 | -0.85 | -0.57 | -0.87 | 0/3 |
| Fixed configuration (no SLM, hindsight) | Gain (pts) | -1.83 | -1.39 | -0.30 | -1.18 | 0/3 |

## Deployed configurations (topology, model size)

- SLM Agent: mesh, 130570 params ×3
- Random configuration (no SLM): directed_ring, 324394 params ×2; bidirectional_ring, 324394 params ×1
- Fixed configuration (no SLM, hindsight): mesh, 130570 params ×3

The fixed configuration is the SLM Agent's own most frequent first choice, frozen without feedback (a hindsight control, not an independent baseline). Every completed seed is reported.
