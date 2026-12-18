# Parts K, L, M: consistency, second SLM, twin feedback (alpha = 0.5)

Pre-registered in docs/ablation-adaptability-plan.md (fbb4e67). 45 runs, code e285984, 0 fallback decisions.
Gain = best test accuracy minus the run's own initial model, in points; 9 paired cells.

## Summary per arm (mean over 9 cells)

| Arm | Best test acc | Gain | Configs trained | Minutes | Fallbacks | Repeat-twice decisions |
|---|---:|---:|---:|---:|---:|---:|
| slm_direct r1 | 90.78 | +10.73 | 2.00 | 17.3 | 0 | 0 |
| slm_direct_phi | 85.02 | +4.44 | 1.00 | 14.3 | 0 | 2 |
| slm_direct_notwin | 90.60 | +9.96 | 3.00 | 21.2 | 0 | 0 |

## L and M (primary, Holm over 2)

| Comparison | Mean diff | 95% CI | p (t) | p (Holm) | p (Wilcoxon) | first ahead |
|---|---:|---|---:|---:|---:|---:|
| L: Phi-4-mini minus Qwen r1 (gain) | -6.28 | [-7.73, -4.90] | < 0.001 | < 0.001 | 0.004 | 0/9 |
| M: Qwen r1 minus no-twin (gain) | +0.76 | [-0.09, +1.75] | 0.167 | 0.167 | 0.250 | 5/9 |

Secondary (not Holm-corrected):

| Comparison | Mean diff | 95% CI | p (t) | p (Holm) | p (Wilcoxon) | first ahead |
|---|---:|---|---:|---:|---:|---:|
| L vs mean of Qwen r1-r3 (gain) | -6.15 | [-7.46, -4.86] | < 0.001 | - | 0.004 | 0/9 |
| M vs mean of Qwen r1-r3 (gain) | +0.63 | [+0.15, +1.14] | 0.046 | - | 0.039 | 7/9 |
| L best test accuracy | -5.77 | [-7.09, -4.45] | < 0.001 | - | 0.004 | 0/9 |
| M best test accuracy | +0.19 | [+0.01, +0.40] | 0.118 | - | 0.164 | 5/9 |

## K: consistency of the SLM Agent over 3 repeat runs (descriptive)

* Deployed configuration identical in all 3 runs: 1/9 cells.
* Per setting identical: topology 9/9, aggregation 8/9, sync_mode 9/9, lr_factor 2/9, batch_size 3/9, model 9/9.
* Pooled within-cell SD: gain 0.96 points, best test accuracy 0.18 points.
* ICC(1,1) of gain: 0.96. Most of the between-cell variance is between datasets, so a high ICC is
  expected; the within-cell SD of best test accuracy is the better read of run-to-run spread. The
  within-cell SD of gain also contains the spread of the run's own initial model.

## Exploratory (not pre-registered)

| Comparison | Mean diff | 95% CI | p (t) | p (Holm) | p (Wilcoxon) | first ahead |
|---|---:|---|---:|---:|---:|---:|
| Configs trained: Qwen r1 minus no-twin | -1.00 | [-1.00, -1.00] | < 0.001 | - | 0.004 | 0/9 |
| Minutes: Qwen r1 minus no-twin | -3.91 | [-4.60, -3.12] | < 0.001 | - | 0.004 | 0/9 |

Configs trained: the SLM Agent always trained 2 configurations and the no-twin arm always 3, so the
difference is constant (-1 in all 9 cells) and its t-test is degenerate; read it as 9/9, not as a p-value.
Phi-4-mini's 1 configuration includes 2 runs where it repeated a trained configuration twice and the
default configuration was trained again.

## SLM overhead per decision (from the backend's decision trace, slm-agent-klm-traces-2026-12.json)

| Arm | Runs | Decisions | Model(s) seen | Calls / decision | Second call (repeat) | Repairs | Latency median (s) | Latency p95 (s) | SLM time / run (s) | Share of run time |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| SLM Agent (Qwen), r1-r3 | 27 | 78 | qwen3.5:4b | 1.10 | 8 | 9 | 9.4 | 17.8 | 29.7 | 3.0% |
| Phi-4-mini, r1 | 9 | 18 | phi4-mini | 2.00 | 18 | 14 | 10.4 | 16.8 | 24.4 | 2.8% |
| No twin feedback, r1 | 9 | 27 | qwen3.5:4b | 1.00 | 0 | 0 | 9.1 | 9.8 | 27.5 | 2.2% |

Latency is the backend's wall-clock for the whole decision (prompt, master route, Ollama on the master
Jetson, parsing), including a second call when the answer repeated a trained configuration.

Memory on the master Jetson (8 GB, measured 2026-12-19 with `ollama ps` after the campaign): Qwen3.5 4B
loaded with a 4,096-token context takes 3.1 GB, 100% on the GPU; the master used 5.9 of 7.6 GB in all.
Phi-4-mini's weights are 2.5 GB on disk (not measured loaded).

## Cells (best test accuracy, %)

| Cell | Qwen r1 / r2 / r3 | Phi-4-mini | No twin |
|---|---|---:|---:|
| fashion_mnist/17 | 90.74 / 90.64 / 90.44 | 85.27 | 90.53 |
| fashion_mnist/42 | 90.06 / 90.13 / 89.92 | 83.21 | 89.66 |
| fashion_mnist/2026 | 90.32 / 90.60 / 90.76 | 84.32 | 90.48 |
| femnist/17 | 82.93 / 83.32 / 82.92 | 76.02 | 82.69 |
| femnist/42 | 83.19 / 83.84 / 83.36 | 75.26 | 82.91 |
| femnist/2026 | 82.80 / 82.59 / 82.45 | 73.82 | 81.94 |
| mnist/17 | 98.83 / 98.90 / 98.97 | 95.33 | 98.90 |
| mnist/42 | 99.11 / 99.09 / 99.03 | 95.17 | 99.19 |
| mnist/2026 | 99.08 / 99.25 / 99.25 | 96.76 | 99.09 |
