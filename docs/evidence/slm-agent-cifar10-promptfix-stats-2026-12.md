# SLM Agent: CIFAR-10 with the corrected prompt (part G) vs. parts E and F

Plan: `docs/ablation-adaptability-plan.md`, additions E, F and G (fixed before data). G = SLM Agent with the corrected model description (tag promptfix-2026-12); the E SLM Agent and fixed rows used the wrong description and are shown for reference only. CIFAR-10, split `dirichlet_a05`, tag `interleaved-2026-12`, 20 rounds × 5 epochs. Seeds analysed (all three arms completed): [17, 42, 2026]. Descriptive only: n ≤ 3, no significance test.

## Per-arm (mean ± SD over seeds)

| Arm | Test acc (%) | Initial (%) | Gain (pts) | Data sent (GB) | Wall-clock (min) | Experiments |
|---|---:|---:|---:|---:|---:|---:|
| SLM Agent (corrected prompt) | 78.34 ± 5.66 | 69.18 ± 0.26 | 9.16 ± 5.42 | 0.52 | 142.4 | 3.0 |
| SLM Agent (wrong model description) | 76.23 ± 0.61 | 69.15 ± 1.02 | 7.07 ± 1.14 | 0.45 | 137.4 | 3.0 |
| Random configuration (no SLM) | 70.02 ± 2.15 | 68.74 ± 0.35 | 1.28 ± 2.22 | 0.31 | 143.6 | 3.0 |
| Fixed configuration (no SLM, hindsight) | 77.10 ± 0.49 | 68.85 ± 0.55 | 8.25 ± 0.38 | 0.33 | 63.9 | 2.0 |
| Complete graph | 83.27 ± 0.68 | 69.12 ± 1.05 | 14.15 ± 0.44 | 4.26 | 215.3 | 4.0 |
| FL-MAESTRO LLM agents | 79.86 ± 6.48 | 69.07 ± 0.93 | 10.79 ± 6.00 | 3.60 | 220.8 | 4.0 |

## Per seed: best test accuracy (%) and gain (pts)

| Seed | SLM Agent (corrected prompt) acc | gain | SLM Agent (wrong model description) acc | gain | Random configuration (no SLM) acc | gain | Fixed configuration (no SLM, hindsight) acc | gain | Complete graph acc | gain | FL-MAESTRO LLM agents acc | gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 75.14 | +6.17 | 75.60 | +6.01 | 69.13 | +0.00 | 76.79 | +7.84 | 82.90 | +14.64 | 83.50 | +14.89 |
| 42 | 84.88 | +15.42 | 76.82 | +6.94 | 72.47 | +3.85 | 77.67 | +8.33 | 84.06 | +13.78 | 83.70 | +13.57 |
| 2026 | 75.00 | +5.89 | 76.27 | +8.27 | 68.46 | +0.00 | 76.84 | +8.58 | 82.86 | +14.04 | 72.38 | +3.91 |

## Paired differences, SLM Agent (corrected prompt) minus other (per seed; mean)

| vs. | Metric | seed 17 | seed 42 | seed 2026 | Mean | SLM Agent ahead |
|---|---|---:|---:|---:|---:|---:|
| SLM Agent (wrong model description) | Test acc (pts) | -0.47 | +8.07 | -1.26 | +2.11 | 1/3 |
| SLM Agent (wrong model description) | Gain (pts) | +0.16 | +8.48 | -2.38 | +2.08 | 2/3 |
| Random configuration (no SLM) | Test acc (pts) | +6.00 | +12.41 | +6.54 | +8.32 | 3/3 |
| Random configuration (no SLM) | Gain (pts) | +6.17 | +11.57 | +5.89 | +7.88 | 3/3 |
| Fixed configuration (no SLM, hindsight) | Test acc (pts) | -1.65 | +7.21 | -1.83 | +1.24 | 1/3 |
| Fixed configuration (no SLM, hindsight) | Gain (pts) | -1.67 | +7.09 | -2.69 | +0.91 | 1/3 |
| Complete graph | Test acc (pts) | -7.76 | +0.82 | -7.86 | -4.93 | 1/3 |
| Complete graph | Gain (pts) | -8.47 | +1.64 | -8.15 | -4.99 | 1/3 |
| FL-MAESTRO LLM agents | Test acc (pts) | -8.36 | +1.18 | +2.63 | -1.52 | 2/3 |
| FL-MAESTRO LLM agents | Gain (pts) | -8.73 | +1.85 | +1.98 | -1.63 | 2/3 |

## Deployed configurations (topology, model size)

- SLM Agent (corrected prompt): mesh, 130570 params ×2; mesh, 324394 params ×1
- SLM Agent (wrong model description): mesh, 130570 params ×3
- Random configuration (no SLM): directed_ring, 324394 params ×2; bidirectional_ring, 324394 params ×1
- Fixed configuration (no SLM, hindsight): mesh, 130570 params ×3
- Complete graph: mesh, 324394 params ×3
- FL-MAESTRO LLM agents: mesh, 324394 params ×2; star, 324394 params ×1

The fixed configuration is the SLM Agent's own most frequent first choice, frozen without feedback (a hindsight control, not an independent baseline). Every completed seed is reported.
