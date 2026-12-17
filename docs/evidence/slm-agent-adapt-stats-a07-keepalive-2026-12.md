# Part I sensitivity: FL-MAESTRO cells re-run with a working SLM service

Plan: `docs/ablation-adaptability-plan.md`, part I (logged 2026-12-15 13:55, before the re-runs). Split `dirichlet_a07`; original tag `adapt-2026-12`, re-run tag `keepalive-2026-12`. The pre-registered result is the original; this is a sensitivity analysis.

## Re-run cells (FL-MAESTRO)

| Cell | Original fallbacks | Original test (%) | Re-run fallbacks | Re-run test (%) | Original gain | Re-run gain |
|---|---:|---:|---:|---:|---:|---:|
| femnist seed 17 | 1 | 81.76 | 0 | 82.69 | +9.01 | +9.85 |
| femnist seed 2026 | 1 | 80.86 | 0 | 81.04 | +9.53 | +8.39 |
| mnist seed 42 | 1 | 97.09 | 0 | 98.60 | +0.81 | +2.04 |

## Original (pre-registered): gain over own initial model, SLM Agent minus arm

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +1.20 | [+0.56, +1.91] | 9/9 | 3.30 | 0.011 | 0.026 | 0.004 | Yes |
| FL-MAESTRO LLM agents | +0.68 | [+0.04, +1.22] | 8/9 | 2.14 | 0.065 | 0.065 | 0.074 | No |
| Random configuration (no SLM) | +4.37 | [+2.13, +6.84] | 9/9 | 3.46 | 0.009 | 0.026 | 0.004 | Yes |

## With the 3 re-run cells: gain over own initial model, SLM Agent minus arm

| SLM Agent vs. | Mean diff | 95% bootstrap CI | SLM Agent ahead | t | p (t) | p (Holm) | p (Wilcoxon) | Significant |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Complete graph | +1.20 | [+0.56, +1.91] | 9/9 | 3.30 | 0.011 | 0.026 | 0.004 | Yes |
| FL-MAESTRO LLM agents | +0.58 | [-0.04, +1.17] | 8/9 | 1.77 | 0.114 | 0.114 | 0.098 | No |
| Random configuration (no SLM) | +4.37 | [+2.13, +6.84] | 9/9 | 3.46 | 0.009 | 0.026 | 0.004 | Yes |
