# Fix: sweeps select by validation accuracy (2026-12-08)

## Bug

The supervisor's sweep tools (`optimize_topology`, `optimize_aggregation`, `optimize_sync`)
kept the candidate chosen by the master's quality-gated reward. That reward is
0.5 quality + 0.2 learning speed + 0.15 bandwidth efficiency + 0.15 wait efficiency.

Every run of this study has validation accuracy as its goal, and every compared arm selects
by validation accuracy. The bandwidth and waiting terms favour sparse graphs, so the sweep
often kept a less accurate candidate.

| Run | Sweep | Kept (reward) | Most accurate |
|---|---|---|---|
| MNIST, seed 42 | topology | chain, 0.9803 | mesh, 0.9866 |
| MNIST, seed 17 | aggregation | trimmed_mean, 0.9717 | fedavg, 0.9764 |
| MNIST, seed 42 | aggregation | trimmed_mean, 0.9813 | metropolis, 0.9814 |
| MNIST, seed 2026 | aggregation | fedavg, 0.9795 | trimmed_mean, 0.9812 |
| MNIST, seed 17 | sync | semi_sync, 0.9760 | sync, 0.9796 |
| Fashion-MNIST, seed 17 | aggregation | uniform, 0.9034 | fedavg, 0.9046 |
| Fashion-MNIST, seed 42 | topology | mesh, 0.8742 | bidirectional_ring, 0.8802 |

Values are the mean final-round worker validation accuracy.

## Fix

Each sweep now keeps the candidate with the highest mean final-round worker validation
accuracy. This is the metric that `measure_step` and the run's model selection already use.
The reward's choice is still recorded, as `reward_selected`, and the sweep tool descriptions
say how they select. Nothing else changes: the model, the prompt, the budget and the accept or
revert rule are the same.

## Effect on the literature campaign (`interleaved-2026-12`)

- **Not affected:** the literature baselines never call the sweep tools. Their runs stand.
- **Re-run:** the base SLM runs that finished with the bug (MNIST seeds 17, 42 and 2026;
  Fashion-MNIST seed 17) and the one in progress (Fashion-MNIST seed 42) are re-run with the
  fixed code, in the same campaign.
- **Kept:** their old records are kept as `*-base-*-sweepbug.json` and are not part of the
  comparison.
