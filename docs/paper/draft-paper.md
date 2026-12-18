# Paper draft: an on-device SLM Agent that configures decentralized federated learning

Status: working draft, 2026-12-19. This file replaces `draft-core-sections.md`, which describes the
earlier step-choosing agent. Sections 5–7 (setup, results, limitations) are written first. Sections 1–4
and 8 are rewritten next, from the earlier draft and the plans.

Scope, decided by the author: MNIST, Fashion-MNIST and FEMNIST only. Every number comes from a committed
evidence file under `docs/evidence/` (named in each subsection). Analyses were fixed in a plan before the
data, unless marked *exploratory*.

Working title: *An On-Device Small Language Model Agent for Configuring Decentralized Federated Learning
on a Jetson Cluster with Digital-Twin Feedback*

---

## 5. Experimental setup

**Cluster.** Eight NVIDIA Jetson Orin Nano workers train and exchange models peer to peer over one shared
Wi-Fi network. A ninth Jetson (the master, 8 GB) dispatches training and serves the SLM through Ollama. A
host PC runs the supervisor and the digital twin network (DTN), which mirrors the cluster, admits each
step and scores every model on global validation and test splits.

**Data.** MNIST, Fashion-MNIST and FEMNIST, split over the 8 workers by a Dirichlet(α) label split with
α = 0.5 (main setting), 0.1 (strong non-IID) and 0.7 (weak non-IID). Seeds 17, 42 and 2026. A cell is one
(dataset, seed) pair, so every comparison is paired over 9 cells.

**Training budget per experiment.** MNIST 5 rounds × 3 local epochs, Fashion-MNIST 10 × 5, FEMNIST 15 × 5,
the same for every arm. Each run first trains the dataset's baseline CNN on a directed ring with FedAvg and
semi-synchronous mixing, from one installed initial model shared by all workers.

**SLM Agent (`slm_direct`).** Qwen3.5 4B (Q4_K_M, 4,096-token context) on the master Jetson. After the
baseline it may train up to 3 configurations (7-experiment cap). For each trial it answers in JSON with a
whole configuration or with *finish*:

| Setting | Options |
|---|---|
| Model | small (the dataset's baseline CNN) or large (3 conv layers, 16-64-64 channels, kernel 5) |
| Topology | directed ring, chain, star, bidirectional ring, exponential, mesh |
| Aggregation | FedAvg, uniform, Metropolis, trimmed mean |
| Synchronization | sync, semi-sync, async |
| Learning rate | 0.3×, 1×, 3× the baseline's |
| Batch size | the dataset's allowed sizes (32 or 64) |

- **Twin feedback.** The prompt state holds every trained configuration with its measured validation
  accuracy, data sent and minutes, the data one trial would send for each model and topology, and the
  cluster summary (workers ready, minimum free memory).
- **Prior knowledge, disclosed.** The prompt cites one literature fact (sparse graphs lose accuracy under
  non-IID data; Koloskova et al., ICML 2020). The large model is the architecture an earlier NAS selected
  on these datasets (on validation data); here it is a fixed menu option.
- **Exchange.** Every training after the baseline exchanges int8 weights; baselines exchange float32.
- **Selection.** The run's model is the trial with the best global validation accuracy. Test accuracy is
  read only for that model.
- **Guards.** An illegal value is replaced by the baseline's value; a repeated configuration triggers one
  second call; if the SLM is unreachable the baseline's configuration is trained and logged as a fallback.

**Baselines.** All at the same rounds × epochs and at most 3 trainings after the baseline, float32
exchange. The literature arms search topology, aggregation, synchronization, learning rate and batch size
on the dataset's baseline CNN; **none of them has the large-model option** (see Section 7).

| Arm | What chooses the configuration |
|---|---|
| Complete graph (Koloskova et al., 2020) | trial 1: mesh, uniform weights, sync; trials 2–3: TPE over learning rate and batch size with that structure fixed |
| Ring (same source) | the same with a bidirectional ring |
| FedProx (Li et al., MLSys 2020) | the baseline's structure with a proximal term; TPE over learning rate, batch size and μ |
| FL-MAESTRO LLM agents (Wu et al., GLOBECOM 2026) | its specialist LLM agents (topology, resources, aggregation) and coordinator, run on the same on-device Qwen3.5 4B |
| FL-MAESTRO rules (same source) | its rule-based joint policy from the measured link bandwidth; TPE for the free settings |
| Random search, TPE (Optuna) | 3 configurations from the space above |
| Hyperband (Li et al., JMLR 2017) | its one bracket that fits 3 full trainings: successive halving, 6 → 2 → 1 configurations |
| Random configuration (no SLM) | the SLM Agent's code and menu, including the large model, with each configuration drawn at random (decision ablation) |

**Metric.** Primary: *gain*, the best test accuracy of the selected model minus the test accuracy of the
run's own baseline, in points. Secondary: best test accuracy. Cost: data sent (GB), wall-clock (min), and
peer waiting (worker-min).

**Statistics.** Paired over 9 cells: two-sided paired t-test, Holm-corrected within each pre-registered
family; Wilcoxon signed-rank; 95% bootstrap CI (10,000 resamples, seed 0). A difference is claimed only
when it is Holm-significant at 0.05.

**Reproducibility.** Every run records the backend commit and refuses uncommitted code. Runs with an SLM
service failure are re-run once after a fix and reported (Section 7).

## 6. Results

### 6.1 Against the literature at α = 0.5

Source: `direct-stats-interleaved-2026-12.md` (plan `docs/slm-direct-plan.md`, Holm over 8).

| Arm | Gain (pts) | Test acc. (%) | Data sent (GB) | Wall-clock (min) |
|---|---:|---:|---:|---:|
| **SLM Agent** | **10.55** | **90.83** | 0.14 | **17.7** |
| Complete graph | 9.28 | 89.57 | 0.22 | 22.6 |
| FL-MAESTRO LLM agents | 8.21 | 89.14 | 0.22 | 27.6 |
| Hyperband | 6.96 | 87.04 | 0.13 | 28.8 |
| TPE | 3.50 | 83.96 | 0.09 | 22.9 |
| Random search | 3.33 | 83.74 | 0.08 | 21.6 |
| Ring | 2.54 | 83.02 | 0.07 | 23.1 |
| FL-MAESTRO rules | 1.87 | 82.71 | 0.06 | 21.9 |
| FedProx | 0.65 | 81.30 | 0.04 | 32.3 |

- The SLM Agent has the highest mean gain and accuracy. Its gain is Holm-significantly larger than 6 of the
  8 arms: FL-MAESTRO LLM agents (+2.33, p = 0.012), random search (+7.22), TPE (+7.04), ring (+8.01),
  FL-MAESTRO rules (+8.68) and FedProx (+9.90).
- Against the complete graph (+1.27, p = 0.054) and Hyperband (+3.59, p = 0.054) the gain difference is
  not significant after correction. On best test accuracy (secondary) it is ahead of the complete graph
  in 9/9 cells (+1.26, p = 0.006) and of Hyperband (+3.79, p = 0.016).
- It is also cheaper than the two strongest arms in 9/9 cells: 0.65× the data of the complete graph and
  of FL-MAESTRO LLM agents, 0.78× and 0.64× their wall-clock.
- No arm is both more accurate and cheaper (Pareto-optimal on accuracy vs. data sent).
- Disclosure: the SLM Agent exchanges int8 after the baseline, the literature arms float32.

### 6.2 Where the gain comes from (component ablation)

Source: `slm-agent-ablation-stats-interleaved-2026-12.md`. Each deployed configuration is retrained with
one component reverted to the baseline's (9 cells; learning rate and batch size apply in 7).

| Component removed | Accuracy lost (pts) | 95% CI | Holm p | Cost effect |
|---|---:|---|---:|---|
| Mesh topology | 5.60 | [3.96, 7.03] | < 0.001 | the mesh sends 7× the data of the ring |
| Large model | 2.34 | [1.29, 3.38] | 0.010 | — |
| int8 exchange | −0.11 (none) | [−0.28, 0.05] | 0.367 | int8 sends 0.24× the data |
| Learning rate and batch size | −0.22 (none) | [−0.49, 0.03] | 0.367 | — |

The gain comes from the topology and the model. int8 costs no accuracy and cuts data to a quarter.

### 6.3 Is the SLM needed? (decision ablation)

Source: `slm-agent-controls-stats-interleaved-2026-12.md`. The same agent code with each configuration
drawn at random gains 3.87 points less (95% CI [2.39, 5.49], 9/9 cells, Holm p = 0.003).

### 6.3b Equal menu: SLM Agent vs. TPE over the same choices (N)

Source: `slm-agent-eqmenu-stats-2026-12.md` (plan part N, pre-registered, single comparison). TPE gets the
SLM Agent's whole menu, large model included, the same int8 exchange, selection and 3 trials, run
interleaved with the SLM Agent (9 cells, α = 0.5).

| | SLM Agent | TPE, same menu |
|---|---:|---:|
| Gain (pts) | 10.53 | 4.29 |
| Best test accuracy (%) | 90.89 | 84.69 |
| Configurations trained per run | 2.0 | 3.0 |
| Wall-clock per run (min) | 17.2 | 21.7 |

- The SLM Agent gains 6.24 points more (95% CI [+3.49, +9.26], p = 0.004, ahead in 9/9 cells) with one
  trial fewer and 4.5 min less per run.
- TPE found the large model in 5/9 cells but the mesh in none; the SLM Agent chose large + mesh in 9/9.
  With 3 trials in a space of 2,592 configurations, a search procedure cannot find what the SLM's prior
  knowledge picks first. The SLM Agent's advantage is therefore not explained by its menu alone.

### 6.4 Adaptability to the degree of non-IID data

Sources: `slm-agent-adapt-stats-a01-2026-12.md`, `slm-agent-adapt-stats-a07-2026-12.md`,
`slm-agent-adapt-stats-a07-keepalive-2026-12.md`.

| Gain difference, SLM Agent minus | α = 0.1 (strong) | α = 0.5 | α = 0.7 (weak) |
|---|---|---|---|
| Complete graph | **+6.88** (p = 0.018) | +1.27 (p = 0.054) | **+1.20** (p = 0.026) |
| FL-MAESTRO LLM agents | **+11.98** (p = 0.029) | **+2.33** (p = 0.012) | +0.68 (p = 0.065) |
| Random configuration | — | **+3.87** (p = 0.003) | **+4.37** (p = 0.026) |

Holm p in brackets; bold = Holm-significant.

- The stronger the label skew, the larger the SLM Agent's advantage. At α = 0.1 it reaches 79.67% mean
  test accuracy against 72.82% (complete graph) and 67.81% (FL-MAESTRO LLM agents), with less data
  (0.14 vs. 0.22 and 0.20 GB) and less wall-clock (19.9 vs. 27.7 and 31.9 min).
- At α = 0.7 the gain over FL-MAESTRO LLM agents is not detected (+0.68, 8/9 cells ahead). On best test
  accuracy (secondary) it is ahead in 9/9 (+1.51, p = 0.011). We report the two as comparable on gain.
- Sensitivity: three FL-MAESTRO cells at α = 0.7 had one SLM-service fallback each. Re-run with a working
  service, the difference is +0.58 (p = 0.114); no conclusion changes.

### 6.5 Consistency of the SLM Agent's decisions (K)

Source: `slm-agent-klm-stats-2026-12.md` (plan part K, descriptive). The SLM Agent was run three times per
cell at α = 0.5 with the current prompt.

- Topology, synchronization and model size were the same in all three runs in 9/9 cells (aggregation
  8/9). The learning rate (2/9) and batch size (3/9) varied, so the full configuration matched in 1/9.
- The within-cell SD of best test accuracy was 0.18 points; the arms in Sections 6.1–6.4 differ by 1 to
  10 points.
- Mean best test accuracy over the 27 runs equals that of the Section 6.1 runs, which used an earlier
  prompt wording (90.78% vs. 90.83%).

### 6.6 A second SLM: Phi-4-mini (L)

Same agent, prompt and code with Phi-4-mini 3.8B (9 cells, α = 0.5):

| | Qwen3.5 4B | Phi-4-mini 3.8B |
|---|---:|---:|
| Gain (pts) | 10.73 | 4.44 |
| Best test accuracy (%) | 90.78 | 85.02 |
| Configurations trained per run | 2.0 | 1.0 |
| Decisions that repeated a trained configuration | 8 of 78 | 18 of 18 |

- Phi-4-mini gains 6.28 points less (95% CI [−7.73, −4.90], 0/9 cells ahead, Holm p < 0.001).
- Every Phi-4-mini decision first repeated a trained configuration; in the runs we inspected its
  stated reason did not match its action. The method needs an SLM that follows the measured history. It does not transfer
  to any small model.

### 6.7 What the twin's feedback adds (M)

Same agent with the measured results removed from the prompt (it still sees which configurations were
trained, so it does not repeat one):

| | With twin feedback | Without |
|---|---:|---:|
| Gain (pts) | 10.73 | 9.96 |
| Best test accuracy (%) | 90.78 | 90.60 |
| Configurations trained per run | 2.0 | 3.0 |
| Wall-clock per run (min) | 17.3 | 21.2 |

- The accuracy effect is not detected: +0.76 points of gain (95% CI [−0.09, +1.75], Holm p = 0.167).
  Against the mean of three Qwen runs it is +0.63 (p = 0.046, secondary, uncorrected).
- *Exploratory (not pre-registered):* with the feedback the agent stopped after 2 configurations in 9/9
  cells, the no-feedback agent always trained 3, saving 3.9 min per run (−18%) at the same accuracy.
- So the agent's first choice comes mainly from its prior knowledge; the twin's measurements let it stop
  early. We claim the second, not an accuracy gain from the twin.

### 6.8 Overhead of the on-device SLM

Source: the backend's per-decision trace, `slm-agent-klm-traces-2026-12.json` (45 runs, 123 decisions).

| | Qwen3.5 4B | Phi-4-mini |
|---|---:|---:|
| Latency per decision, median (p95) | 9.4 s (17.8 s) | 10.4 s (16.8 s) |
| Calls per decision | 1.10 | 2.00 |
| SLM time per run | 29.7 s | 24.4 s |
| Share of run wall-clock | 3.0% | 2.8% |

Qwen3.5 4B occupies 3.1 GB of the master's 8 GB, all on the GPU (4,096-token context).

## 7. Limitations and threats to validity

- **Scale.** One cluster of 8 workers on one Wi-Fi network; three image datasets; 9 cells per
  comparison. Effects of about 1 point or less can go undetected.
- **Prior knowledge.** The large-model option and the topology fact in the prompt come from earlier
  runs and the literature. Section 6.7 shows that most of the accuracy comes from this prior; the
  random-configuration ablation (6.3) shows it still has to be applied by the SLM.
- **Model menu.** The SLM Agent may choose the large model; the literature arms keep the baseline CNN.
  The large model is worth 2.34 points (6.2), more than the SLM Agent's gain over the complete graph
  (+1.27). The comparison in 6.1 is therefore between methods as designed, not at an equal menu. The
  equal-menu controls answer this: random choices from the same menu lose 3.87 points (6.3) and TPE over
  the same menu loses 6.24 points (6.3b).
- **Exchange precision.** The SLM Agent exchanges int8, the baselines float32; the component ablation
  shows int8 does not change accuracy (6.2).
- **Same-week comparisons only.** Arms of one comparison were run interleaved in the same window.
  Numbers from different sections were run in different weeks and are not compared directly.
- **SLM service faults.** Runs with a fallback because the SLM service failed were re-run once and
  reported: three FL-MAESTRO cells at α = 0.7 (6.4). No K/L/M run had a fallback.
- **Decoding.** Temperature 0.1 without a fixed seed; Section 6.5 measures the resulting spread.
- **Energy** was not measured.
- **Orchestration** is centralized: the supervisor runs on the host PC and only the SLM runs on the
  master Jetson. Training and model exchange are peer to peer.
