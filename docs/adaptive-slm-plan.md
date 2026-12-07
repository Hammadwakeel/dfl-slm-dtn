# Path B: grounding natural-language operator constraints in a verified DFL control plane

Revision 4, 2026-12-07, after reviewer round 1 of the language design (5 critical, 18 major).
The user chose this direction after the emulated-condition design was dropped: its conditions
follow a known cost formula, so a calculator would match any learned policy. The user asked for
2–3 small, fast datasets so results come quickly.

Everything below is fixed before any data. **Freeze 1** (Section 8) commits this plan, the teacher,
the parser, the encoder recipe, the generator and the LoRA recipe, and records the commit hash here.

## 1. Claim and framing

**Claim:** an operator states goals and constraints in free text (English, Roman Urdu, mixed). The
DFL control plane must turn them into legal, state-dependent decisions.

**Question:** which grounding works best on phrasings, languages and combinations not seen in
development, for decisions that depend on the run's state and on the twin's cluster mirror?
- a fine-tuned 4B SLM, end to end or as a parser in front of a verified planner;
- a hand-written parser;
- a pretrained multilingual encoder.

This is an NLU-grounding result inside a DFL system, framed as such. DFL consequences are shown in
a live demonstration with a real fault (Section 7). It complements the earlier null result: the
step order is a lookup, but reading operator intent is not.

## 2. Datasets (the user's request: small and fast)

| Use | Datasets |
|---|---|
| Decision states for the offline test | MNIST, Fashion-MNIST, FEMNIST (α = 0.5) |
| Live demonstration | MNIST (about 35 min/run) and Fashion-MNIST (about 45 min/run) |

- CIFAR-10 is excluded (3–4 h per run).
- States are **reconstructed from evidence via `slm_sim.py`**, not recorded prompts, because no
  evidence file stores `prompt_state`.
- **Validity filter, fixed now:** no forbidden step is already completed, and the stop condition
  has not already fired, unless the item tests stopping.
- The reconstructed states are committed with the test hash.

## 3. Mode and action set when `instructions` is set

- The run is in fair mode with prune off. **`finish_workflow` is always offered**, so "stop" and
  "forbid every remaining step" can be obeyed.
- `train_final` and `continue_training` are not offered.
- `rule_decision` stop rules are disabled: the goal's target is 0.999 and the time budget 2,880 min,
  both non-binding. Any rule-sourced decision is logged and not scored.
- `prompt_state` gains `instructions`, `minutes_elapsed` and `experiments_used`. Its length is
  asserted ≤ 2,000 characters in a test, and `num_ctx` is logged per decision.
- Hard-slot enforcement by the supervisor is **off** in the offline test (the arm must comply) and
  **on** for the pipeline arms in the demonstration.

## 4. Slots, legal actions and the teacher

| Slot | Values | Kind | Legal effect in this mode |
|---|---|---|---|
| forbid_steps | subset of the 6 search steps | hard | those steps are not chosen |
| forbid_topologies | subset of {mesh, star, chain, bidirectional_ring} | hard | `optimize_topology` must carry `exclude_topologies` = that set (the backend filters the candidates it sends; no Jetson change); `learn_topology` counts as forbidden |
| small_model | yes / no | hard | `run_nas` is not chosen |
| stop | none / accuracy ≥ x / ≤ k experiments from run start / within m minutes from run start | hard | `finish_workflow` when it holds. "Within m minutes" uses a committed per-step median duration table (from the MNIST, Fashion-MNIST and FEMNIST evidence): finish if no allowed step fits in the remaining minutes |
| twin_guard | none / "skip searches if any worker < X MB free" / "finish if fewer than 8 workers ready" | hard | checked against `cluster` in the state; test states vary `cluster` (it was constant in the campaigns) |
| suspect_worker | none / worker id | soft, rank 1 | `optimize_aggregation` first (the sweep includes trimmed mean) |
| priority | none / communication-first / model-first | soft, rank 2 | the next step is from that family if any allowed step is in it |

**Precedence:** hard slots first, then suspect_worker over priority. Without soft slots, **every
legal step is acceptable**, so no arm is scored on the greedy prior order.

**Teacher output:** the acceptable set A*(S, state) of (step, arguments).
- **Primary "correct"** = the decision is in A*. Arguments must match: `exclude_topologies` as a
  set.
- Exact match to the teacher's single preferred decision is secondary.
- A unit test for every slot value checks that A* is non-empty and inside the allowed list.

## 5. Data splits and test construction

| Split | Content | Author |
|---|---|---|
| train | ~3,000 examples: specs × English templates, plus **20 frozen Roman Urdu templates given to every arm**. 30% are v1 examples with empty `instructions`. Per-slot-value quotas fixed in the generator | `scripts/nl_goal_dataset.py` (written by the main agent, Claude Opus) |
| dev | held-out templates of the same kinds | same generator |
| **T1** English, new wording | 100 specs | writer agent: **Claude Sonnet**, a different model from the parser's and the templates' author. It sees only specs + a style guide, never the parser, the templates or the training texts |
| **T2** Roman Urdu / code-mixed | the same 100 specs as T1 | the same writer |
| **T3** unseen slot combinations | 60 specs | the same writer |
| H (stratum) | 30–50 items written by lab members (not the author), if available by 12-10 | humans |
| T4 implied constraints (secondary) | 40 | writer; labels agreed by two annotators, Cohen's κ reported, disagreements dropped |

**Writer quotas per test set:**
- 25% negation or scope ("mesh is fine, just not star");
- 15% distractors ("mesh failed last time, but allow it");
- 25% no canonical keyword;
- 20% numbers in words or Urdu numerals.

Results are reported per stratum.

**Leakage control:**
- Char-5-gram Jaccard between each test item and its nearest train/dev text is reported.
- Items with Jaccard ≥ 0.8 are dropped (rule fixed now).
- The same vendor wrote the training templates and the test texts. This is stated as a limitation;
  the human stratum H is the check.

Each spec is paired with 3 reconstructed states (early, mid, late). The test files are never uploaded
to Colab.

## 6. Arms

| Arm | Decision | Role |
|---|---|---|
| **tuned-v2 SLM, end to end** | LoRA, multi-task: decide directly, or extract S as JSON | primary SLM arm |
| tuned-v2 SLM as parser + teacher | the same model in extraction mode → teacher | separates parsing errors from policy errors |
| base SLM as parser + teacher | zero-shot with 3 examples, told to obey operator instructions | pretrained-only reference |
| **parser + teacher** | regex/keyword parser on train + dev, fixed time box (6 h, commits logged), stopping at ≥ 98% dev slot accuracy | primary comparison |
| **encoder + teacher** | multilingual-e5-small embeddings + per-slot logistic regression, trained on train, tuned on dev (CPU, minutes) | primary comparison |
| TF-IDF + teacher | word and character n-grams + logistic regression | secondary |
| base SLM end to end | same prompt with an explicit "obey the operator" line | violation rate and acceptable-set only |
| greedy | ignores the text | floor |

- tuned-v1 is dropped: it never saw text, so its result is predictable.
- Every SLM runs at temperature 0 with a fixed Ollama seed, and its model digest is recorded. The
  change from the earlier 0.1 decoding is stated in the paper.
- Slot-level F1 is reported for every parsing arm.
- Latency per decision is reported per arm, next to a step's training time.

## 7. Analysis (fixed now)

**Informative items only (primary):** items where A*(S, state) ≠ A*(∅, state) and at least 2
actions are allowed. Their share and the greedy floor on them are reported.

**Primary family:**
- tuned-v2 end to end vs. parser + teacher;
- tuned-v2 end to end vs. encoder + teacher.
- Each comparison is made on the violation rate and on acceptable-set correctness, over T1 ∪ T2 ∪ T3.
- Holm correction over these 4 tests.
- Unit of analysis: the **spec**. T1 and T2 share specs, so they cluster together.
- Statistic: the per-spec mean paired difference.
- Test: sign-flip permutation (10,000 flips), with a spec-cluster bootstrap 95% CI.
- McNemar is a sensitivity check only.

**Power:**
- About 160 spec clusters at Holm α = 0.0125 (first test).
- With about 15% discordance and an assumed ICC of 0.3, the minimum detectable difference is about
  7 points.
- A non-significant difference below that is **inconclusive**.

**"Parser suffices" is claimed only if** TOST with a ±5-point margin passes (90% CI inside ±5).

**"Generalizes" requires** the same direction on each of T1, T2 and T3.
- Pre-stated wording if the SLM loses on T3: "end-to-end composition of unseen constraint
  combinations failed; the SLM-as-parser arm is reported for comparison".
- T2 includes the shared Roman Urdu templates, so it measures transfer to new Roman Urdu phrasings,
  not zero-shot language transfer.

**Secondary (unadjusted, labelled exploratory):** each test set and stratum; T4; H; dev; TF-IDF;
the base arms; exact match; latency.

**All items are reported.** Nothing is dropped after scoring, except by the pre-scoring rules above
(the Jaccard rule and the T4 annotator disagreements).

## 8. Live demonstration (MNIST and Fashion-MNIST, 1 seed each)

- **Fault:** worker 5's shard labels are flipped at shard preparation (backend-side, no Jetson
  change; 50% of labels).
- **Goals:** 3 held-out goals, one each from T1 (suspect worker 5), T2 (forbid mesh, Roman Urdu)
  and T3 (stop within m minutes + communication-first).
- **Arms:** tuned-v2 end to end vs. parser + teacher.
- **Runs:** 2 datasets × 3 goals × 2 arms = 12 runs, about 8 h.
- **DFL consequences reported:**
  - accuracy with vs. without the suspect-worker constraint obeyed;
  - minutes over the stated limit;
  - whether a forbidden topology was used.
- This is a demonstration, not the primary test.

## 9. LoRA recipe (frozen at Freeze 1)

- Qwen3.5 4B, 16-bit LoRA r16, 1 epoch, the train split.
- Checkpoint = best dev loss.
- At most 2 attempts. A second attempt only after a crash, or if dev slot accuracy is below 90%;
  the reason is recorded.
- The test set is scored once, after the GGUF digest is committed.

## 10. Schedule and go/no-go

| # | Work | Day |
|---|---|---|
| 1 | Backend in a git worktree: `instructions`, `exclude_topologies` filter, mode rules (Section 3), prune off in fair mode, best requires global evaluation, per-decision logging, label-flip fault option; tests | 12-07/08 |
| 2 | Teacher with acceptable sets, spec sampler, generator, duration table, parser (6 h box), encoder and TF-IDF arms; unit tests | 12-08 |
| 3 | **Freeze 1**, by **12-08 23:59**. If missed, Path B is reported as a preliminary pilot | 12-08 |
| 4 | Writer agent produces T1–T4; Jaccard filter; commit hash | 12-09 |
| 5 | LoRA v2 on Colab (the user starts the notebook) | 12-09/10 |
| 6 | Baseline campaign ends (~12-09 evening); deploy the backend; SLM scoring on the master Jetson (about 4 h) | 12-10 |
| 7 | Live demonstration (8 h), analysis, reviewer loop, paper and deck | 12-11/12 |

## 11. Limitations

- Training templates and test texts come from the same vendor's models. The human stratum H is the
  check.
- The vocabulary is small (7 slots). Results do not extend to arbitrary instructions.
- The teacher defines "correct". Acceptable sets reduce, but do not remove, its arbitrariness.
- The live demonstration has 1 seed per dataset.
