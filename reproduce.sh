#!/usr/bin/env bash
# Runs the full RECAST pipeline in order from the repository root, after Step 1 of
# PREPROCESSING.md has placed the raw data in data/. Every output is written to results/
# and figures/. A complete run takes about 45 minutes on one commodity computer.
set -euo pipefail

# The repository keeps the scripts at its root; the scripts expect them in code/ next to
# data/ and results/, so copy them there first.
mkdir -p code results figures data/processed
cp ./*.py code/

python code/data_prep.py                  # Tables 4 and 5, inputs of Figures 2 to 4
python code/train_lower.py                # deployed controller weights, Figure 5
# Multi seed replication (Tables 7 to 9). Resumable: repeat until it prints ALL DONE.
while true; do
  out=$(python code/seeds.py 1800); echo "$out"
  if echo "$out" | grep -q "ALL DONE"; then break; fi
done
python code/mpc.py                        # receding horizon baselines, H = 6, 12, 24 (Tables 7, 8, 10)
python code/oracle.py                     # perfect foresight bound (Tables 7, 8)
python code/gate.py                       # validation gate on the deployed seed
python code/ablation.py                   # reward design ablation (Table 18)

python code/upper_rev.py sample_a         # surrogate design, three batches of 70
python code/upper_rev.py sample_b
python code/upper_rev.py sample_c
python code/upper_rev.py fit_opt          # Table 11, Pareto set (Tables 12 and 13)
python code/postrev.py                    # representative plans and Table 15
python code/idle_study.py                 # power gating sensitivity (Table 14)
python code/scale_study.py 4              # scale study (Section 8.6)
python code/explain.py                    # Tables 16 and 17, Figure 10

python code/ms_numbers.py                 # every quoted number -> results/ms_numbers.json
python code/figures.py                    # Figures 2 to 5
python code/fig1_framework_rev.py         # Figure 1
python code/figures_rev.py                # Figures 7 to 10
python code/fig6_operational_rev.py       # Figure 6
echo "Done. All quoted numbers are in results/ms_numbers.json"
