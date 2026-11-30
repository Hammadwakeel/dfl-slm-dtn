# Supervisor-SLM fine-tuning dataset

Built by `scripts/slm_finetune_dataset.py --episodes 40 --epsilon 0.3 --seed 2026`
from 38 fair-campaign runs (`docs/evidence/fair-*`). Each line is one decision of a simulated
supervisor run: the exact system prompt, state JSON and tools the supervisor sends to the SLM,
and one teacher tool call with a reason. Split by dataset: CIFAR-10 is the test set and never
informs the teacher; validation is seed 42 of MNIST, Fashion-MNIST and FEMNIST.

## Examples

| Split | Examples | Fair mode | Budget mode | Labels |
|---|---|---|---|---|
| train | 7032 | 4541 | 2491 | optimize_topology 1883, run_nas 1424, train_final 742, optimize_aggregation 724, optimize_sync 643, run_hpo 506, learn_topology 427, prune_model 346, finish_workflow 337 |
| val | 3161 | 2071 | 1090 | optimize_topology 814, run_nas 611, train_final 344, optimize_aggregation 327, optimize_sync 293, run_hpo 261, learn_topology 199, prune_model 164, finish_workflow 148 |
| test | 3698 | 2365 | 1333 | optimize_topology 962, run_nas 749, optimize_aggregation 428, train_final 402, optimize_sync 324, run_hpo 290, learn_topology 222, finish_workflow 195, prune_model 126 |

## Teacher priors (mean measured validation effect, points, training datasets only)

| Split | learn_topology | optimize_aggregation | optimize_sync | optimize_topology | run_hpo | run_nas |
|---|---|---|---|---|---|---|
| dirichlet_a01 | -12.64 | +0.68 | -0.82 | +24.52 | -1.16 | +6.00 |
| dirichlet_a05 | -1.80 | -0.01 | -0.30 | +6.12 | -0.32 | +3.35 |
| dirichlet_a09 | -0.73 | +0.18 | +0.01 | +3.55 | -0.28 | +2.28 |

A step is worth an experiment in budget mode when its prior is at least +1 point; in fair
mode every search step runs and the teacher orders them by prior.

## First training run (Colab T4, 2026-11-28)

16-bit LoRA r16 on 2,000 training decisions, 1 epoch (274 optimizer steps, 2 h 05 min; the T4 has
no bf16, so Unsloth trained in float32). Validation loss 0.058 at step 50 → 0.0041 at the end.
Scored on 149 held-out CIFAR-10 decisions (greedy decoding):

| Model | Valid tool call | Matches teacher (all) | Fair mode (n = 96) | Budget mode (n = 53) |
|---|---|---|---|---|
| Base Qwen3.5 4B | 100 % | 42.3 % | 53.1 % | 22.6 % |
| Fine-tuned | 100 % | 99.3 % | 100 % | 98.1 % |

The base model mostly picks `run_nas` where the teacher (measured priors) picks `optimize_topology`.
That runtime disconnected before the adapter was uploaded, so the notebook now uploads every result
as soon as it exists; the same settings are re-run to produce the deployable model.

## Deployed run (Colab T4, 2026-11-30)

Same settings, trained with a checkpoint pushed to the private Hub repo every 25 steps so a
disconnect only costs the steps since the last push (274 steps, 1 h 53 min, no resume needed).
Validation loss 0.046 at step 50 → 0.0041 at the end. Same 149 held-out decisions:

| Model | Valid tool call | Matches teacher (all) | Fair mode (n = 96) | Budget mode (n = 53) |
|---|---|---|---|---|
| Base Qwen3.5 4B | 100 % | 42.3 % | 53.1 % | 22.6 % |
| Fine-tuned | 100 % | 100 % | 100 % | 100 % |

The LoRA adapter (`lora/`), both eval reports and the Q4_K_M GGUF are in the private repo
`qwen35-4b-dfl-supervisor`. The GGUF is served on the master Jetson as `qwen3.5-dfl:4b`
(same renderer, parser and sampling parameters as `qwen3.5:4b`).

Unsloth's llama.cpp converter fuses `attn_qkv`+`attn_gate` into `attn_qkv_gate` and
`ssm_beta`+`ssm_alpha` into `ssm_beta_alpha`, and keeps the multi-token-prediction block, so
Ollama 0.34 (the engine the base arm ran on) cannot load the GGUF. `unfuse_gguf_for_ollama.py`
splits the fused rows back out byte-wise (no re-quantization; the order was checked against the
base GGUF, r = 0.997 vs ~0 for any other order), drops the MTP block and its per-layer metadata
entry, giving the same 426-tensor, 32-block layout as `qwen3.5:4b`:

    python3 unfuse_gguf_for_ollama.py qwen35-4b-dfl-supervisor-Q4_K_M.gguf qwen35-4b-dfl-supervisor-Q4_K_M-ollama.gguf
    ollama create qwen3.5-dfl:4b -f Modelfile   # FROM the -ollama.gguf, RENDERER/PARSER qwen3.5, base sampling params
