#!/usr/bin/env bash
# Runs the full RECAST pipeline in order. Assumes the layout code/, data/, results/ and that
# Step 1 of PREPROCESSING.md has been completed. Run from the repository root.
set -euo pipefail

required_scripts=(
  code/data_prep.py code/seeds.py code/mpc.py code/gate.py
  code/upper_rev.py code/postrev.py code/scale_study.py code/explain.py
  code/ms_numbers.py code/figures.py code/figures_rev.py
)
missing_scripts=()
for source_file in "${required_scripts[@]}"; do
  [[ -f "$source_file" ]] || missing_scripts+=("$source_file")
done
if (( ${#missing_scripts[@]} )); then
  printf 'Reproduction blocked: required source files are missing from this archive:\n' >&2
  printf '  %s\n' "${missing_scripts[@]}" >&2
  printf 'Add the missing scripts and required data/results, then rerun from the repository root.\n' >&2
  exit 2
fi
mkdir -p results data/processed

python code/data_prep.py                       # Tables 4, 5; Figures 2 to 4 inputs

# Multi seed replication (Tables 7 to 10). Resumable: repeat until it prints ALL DONE.
while true; do
  out=$(python code/seeds.py 1800); echo "$out"
  if echo "$out" | grep -q "ALL DONE"; then break; fi
done
python code/mpc.py                             # MPC baselines, H = 6, 12, 24
python code/gate.py                            # validation gated deployment (Table 9)

python code/upper_rev.py sample_a              # surrogate design, three batches of 70
python code/upper_rev.py sample_b
python code/upper_rev.py sample_c
python code/upper_rev.py fit_opt               # Table 11, Pareto set (Tables 12, 13)

python code/postrev.py                         # representative plans, Tables 14 and 15
python code/scale_study.py 4                   # scale study (Section 8.6)
python code/explain.py                         # Tables 16 and 17, Figure 10

python code/ms_numbers.py                      # consolidates every quoted number
python code/figures.py                         # Figures 1 to 5
python code/figures_rev.py                     # Figures 6 to 10
echo "Done. All quoted numbers are in results/ms_numbers.json"
