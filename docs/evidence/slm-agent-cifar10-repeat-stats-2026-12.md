# CIFAR-10 SLM Agent: repeat (part H) next to the corrected-prompt run (part G)

Pre-registered in `docs/ablation-adaptability-plan.md` (part H, c9ace5e) after G's results were seen. H repeats G exactly; it never replaces G. Test accuracy (%), best model, CIFAR-10 `dirichlet_a05`, 20 rounds x 5 epochs, max 7 experiments.

| Seed | G (corrected prompt) | H (repeat) | Model kept in both runs |
|---|---:|---:|---|
| 17 | 75.14 | 75.14 | large (130,570 params) |
| 42 | 84.88 | 84.32 | small baseline (324,394 params) |
| 2026 | 75.00 | 76.60 | large (130,570 params) |
| Mean ± SD | 78.34 ± 5.66 | 78.69 ± 4.93 | |

Pooled n = 6: **78.51 ± 4.75**.

Per seed the repeat reproduces the same search outcome (same kept model, mesh topology): the seed decides whether the SLM Agent keeps the small baseline CNN (seed 42, ~84-85%) or the smaller `large` CNN (seeds 17 and 2026, ~75-77%). The gap between seeds is the SLM Agent's model choice, not sampling noise. Descriptive only (n = 3 seeds, 2 runs each).
