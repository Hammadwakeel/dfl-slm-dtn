# Fix: sweeps select by validation accuracy, with the run's own model (2026-12-08)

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

## Second fix: the run's model and the global validation split

The first fix still left two mismatches between the sweep and the rest of the run. Both were found by
comparing each sweep's choice with the next measured training.

1. **Another model.** Every sweep candidate trained the master's fixed sweep CNN
   (channels 32-64-64), not the run's model (its NAS result or its baseline design). The ranking was
   then applied to a different model.
2. **Another validation split.** The sweep ranked candidates by each worker's own validation slice,
   which is non-IID. Every other decision of a run (keep or revert, best model) uses the shared,
   class-balanced global validation split. In a sparse graph each worker's model fits its own slice,
   so the local slice overrates sparse graphs.

Today's base-SLM sweeps (MNIST, after the first fix), mean final-round worker accuracy:

| Run | Sweep | Kept (local slice) | Best on the global split |
|---|---|---|---|
| seed 17 | topology | chain: local 0.9812, global 0.9340 | mesh: local 0.9803, global 0.9825 |
| seed 17 | aggregation | uniform: local 0.9843, global 0.9324 | fedavg: local 0.9775, global 0.9366 |
| seed 42 | topology | mesh: local 0.9863, global 0.9835 | mesh (same) |
| seed 42 | aggregation | fedavg: local 0.9855, global 0.9860 | fedavg (same) |
| seed 2026 | topology | chain: local 0.9828, global 0.9698 | mesh: local 0.9819, global 0.9830 |
| seed 2026 | aggregation | uniform: local 0.9840, global 0.9676 | uniform (same) |

**Fix:**
- The sweep trains every candidate with the run's current model design, from fresh weights.
- It ranks the candidates on the global validation split whenever every worker reports it, and
  only otherwise on the workers' own slices. The ranking metric is recorded
  (`candidate_ranking_metric`).
- HPO, which also ranked by the workers' own slices, now ranks on the global split too. NAS already
  did.

## Effect on the literature campaign (`interleaved-2026-12`)

- **Not affected:** the literature baselines never call the sweep tools. Their runs stand.
- **Re-run:** the base SLM runs that finished with the bug (MNIST seeds 17, 42 and 2026;
  Fashion-MNIST seed 17) and the one in progress (Fashion-MNIST seed 42) are re-run with the
  fixed code, in the same campaign.
- **Kept:** their old records are kept as `*-base-*-sweepbug.json` and are not part of the
  comparison.
- **After the second fix:** the base SLM runs made between the two fixes (MNIST seeds 17, 42 and
  2026; the stopped Fashion-MNIST seed 17) are kept as `*-base-*-sweeplocal.json`, not compared, and
  re-run with the final code.

## Third fix: a tie keeps the current setting (commit a6ea68f)

**Bug:** the sweep broke ties by candidate name. In MNIST seed 42 the aggregation sweep scored
fedavg and trimmed_mean at exactly 0.9825 global validation, and the name order switched the run
to trimmed_mean. Its measurement (0.9848) was slightly below the previous step (0.9865). On a mesh
every worker ends with the same model, so exact ties on the shared validation split are common.

**Fix:** a sweep now changes the run's setting only for a candidate that is strictly more accurate
than the current one. On a tie the current setting stays.

**Effect on results:** none for the MNIST runs. The best model is chosen by measured global
validation, so MNIST seed 42 still reports mesh with fedavg (98.79% test). MNIST seeds 17 and 2026
had no ties. The MNIST runs (code 203102c) are kept. Every Fashion-MNIST and FEMNIST base SLM run uses
a6ea68f. Fashion-MNIST seed 17 was stopped at preflight (run 6ed28229, before any training) and
started again with the fixed code.
