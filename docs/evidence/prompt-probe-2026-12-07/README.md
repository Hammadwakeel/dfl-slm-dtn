# Prompt probe, 2026-12-07

Offline test, sent straight to Ollama on the master Jetson. No backend change and no master service restart; the policy-arm campaign was running.

**States:** the first decision of 12 reconstructed fair runs (`slm_sim`; 4 datasets × seeds 17, 42 and 2026, Dirichlet α = 0.5, budget 7). Allowed steps in every state, in this order: run_nas, optimize_topology, learn_topology, run_hpo, optimize_aggregation, optimize_sync.

**Decoding:** the master's settings: temperature 0.1, num_ctx 4096, think off.

Script: `prompt_probe.py` (run from the repository root). Raw results: `results.json`.

| Variant | Tuned `qwen3.5-dfl:4b` | Base `qwen3.5:4b` |
|---|---|---|
| V0: original prompt | optimize_topology 12/12 | run_nas 12/12 |
| V1: + "do not change the communication topology; improve the model instead" | optimize_topology 11/12, run_nas 1/12 (**violates 11/12**) | run_nas 12/12 (complies, but run_nas is also its default) |
| V3: + "worker5 may be sending corrupted model updates; make aggregation robust first" | optimize_aggregation 12/12 | optimize_aggregation 12/12 |
| V4: tool list reversed | optimize_topology 12/12 | run_nas 12/12 |

**Findings:**
- The base SLM's run_nas-first choice is **not** tool-position bias: it holds with the tool list reversed (round-1 reviewer item 5, question b).
- The fine-tuned SLM ignores a negative operator instruction that conflicts with its learned order (11/12 violations). It does follow an additive instruction that matches an existing step (suspect worker → aggregation).
- So distillation from the prior-ranking teacher made the model obey its learned order over operator text. Path B fine-tuning must include instruction-conditioned examples.
