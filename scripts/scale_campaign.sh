#!/bin/bash
# Scalability campaign: 20, 50 and 100 virtual physical AI nodes on the PC (scripts/scale_sim.py).
# MNIST first, then Fashion-MNIST; Dirichlet alpha 0.5; seeds 17, 42, 2026; the SLM Agent and the
# three strongest baselines. Finished runs are skipped, so the campaign can be restarted.
cd "$(dirname "$0")/.."
PY="../dfl-slm-dtn/dtn/backend/.venv-eval/Scripts/python.exe"
for dataset in mnist fashion_mnist; do
  for nodes in 20 50 100; do
    for seed in 17 42 2026; do
      for arm in slm_direct topo_complete maestro_llm direct_random; do
        echo "=== $(date '+%F %T') $dataset n=$nodes seed=$seed $arm"
        "$PY" -X utf8 scripts/scale_sim.py --dataset "$dataset" --nodes "$nodes" --arm "$arm" --seed "$seed" \
          2>&1 | grep -v "WARNING\|oneDNN\|cpu_feature\|rebuild TensorFlow\|^$"
      done
    done
  done
done
echo "=== $(date '+%F %T') scale campaign complete"
