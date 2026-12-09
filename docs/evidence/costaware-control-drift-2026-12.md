# Cost-aware SLM agent: int8 control and drift check (FEMNIST, seed 17)

Planned in `docs/cost-aware-plan.md` ("Fairness" and "Limitation"). One cell: FEMNIST, Dirichlet α = 0.5,
seed 17, 15 rounds × 5 local epochs, 7-experiment budget. Cost is measured from the bytes the workers sent
(`scripts/literature_cost.py`). Test accuracy is that of the validation-best model.

| Run | Data sent | Wall-clock | Peer waiting | Best val | Initial test | Best test | Gain (pts) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Complete graph, float32 (original, 2026-12-07) | 0.356 GB | 26.4 min | 38.6 worker-min | 0.8138 | 70.55% | 81.90% | 11.35 |
| Complete graph, float32 (drift repeat, 2026-12-10) | 0.356 GB | 27.3 min | 39.5 worker-min | 0.8180 | 69.40% | 81.73% | 12.33 |
| Complete graph, int8 (control, 2026-12-10) | 0.107 GB | 27.8 min | 36.3 worker-min | 0.8194 | 69.90% | 82.28% | 12.38 |
| SLM agent, cost-aware | 0.295 GB | 52.5 min | 52.3 worker-min | 0.8317 | 70.01% | 82.96% | 12.96 |
| SLM agent | 1.890 GB | 63.1 min | 75.0 worker-min | 0.8356 | 70.35% | 83.46% | 13.11 |

## What this shows

- **Drift.** The repeat of the complete graph two to three days later reaches 81.73% test against 81.90%
  (−0.17 points), on the same data volume. The cluster did not drift enough to change the comparison.
  The gain differs by about 1 point because the initial model's test accuracy differs (69.40% vs 70.55%).
- **int8 alone.** On the complete graph, int8 cuts data sent by 70% (0.356 → 0.107 GB) with no loss of
  accuracy in this cell (82.28% vs 81.90%).
- **What this means for the claim.** Most of the cost-aware agent's data saving comes from int8, which
  any arm could use. Against the complete graph *with int8*, the cost-aware agent sends 2.8× more data and
  takes 1.9× longer, for +0.68 test points in this one cell. The paper must report the saving as
  "int8 plus the agent's choices", not as the agent's alone, and must state that the literature arms were
  run in float32.
