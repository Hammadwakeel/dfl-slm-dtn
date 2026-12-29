#!/bin/bash
# Scalability campaign: 20 and 100 virtual physical AI nodes on the PC (scripts/scale_sim.py).
# Seeds 17, 42, 2026; the SLM Agent and the three strongest baselines. Finished runs are skipped,
# so the campaign can be restarted. Override with DATASETS="..." SPLITS="..." (defaults below).
cd "$(dirname "$0")/.."
PY="../dfl-slm-dtn/dtn/backend/.venv-eval/Scripts/python.exe"
DATASETS="${DATASETS:-mnist fashion_mnist femnist uci_har gtsrb}"
SPLITS="${SPLITS:-dirichlet_a05 dirichlet_a01}"
for split in $SPLITS; do
  for dataset in $DATASETS; do
    for nodes in 20 100; do
      for seed in 17 42 2026; do
        for arm in slm_direct topo_complete maestro_llm direct_random; do
          echo "=== $(date '+%F %T') $dataset $split n=$nodes seed=$seed $arm"
          "$PY" -X utf8 scripts/scale_sim.py --dataset "$dataset" --split "$split" --nodes "$nodes" --arm "$arm" --seed "$seed" \
            2>&1 | grep -v "WARNING\|oneDNN\|cpu_feature\|rebuild TensorFlow\|^$"
        done
      done
    done
  done
done
echo "=== $(date '+%F %T') scale campaign complete"
