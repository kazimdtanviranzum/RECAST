# Table and figure to script map

> **Status: partial.** The Python source listed below is in the public repository (https://github.com/kazimdtanviranzum/RECAST), currently in a flat layout; move the .py files into `code/` and create `data/` and `results/`. Still missing are the controller training script that writes `results/dqn_models.pkl` and `results/lower_level_results.json`, the oracle script, the ablation script, `rev_samples_c.csv` and the generated `results/` files (see REPOSITORY_STATUS.txt). The driver checks for its source scripts and exits with a missing-file list.

Run `bash reproduce.sh` after completing PREPROCESSING.md. Each row names the script and the
output file from which the item in the manuscript is generated. All numbers quoted in the text are
consolidated in `results/ms_numbers.json` by `code/ms_numbers.py`.

| Manuscript item | Script | Output file(s) |
|---|---|---|
| Table 3 | (dataset inventory) | PREPROCESSING.md |
| Table 4, Figure 2 | code/data_prep.py | data/processed/ci_summary.json, ci_<REGION>_2021Q3.csv |
| Table 5, Figure 4 | code/data_prep.py | data/processed/server_lca.csv, specpower_tables.json |
| Figure 3 | code/figures.py | figures/ |
| Table 6 | (environment) | requirements.txt, environment.yml |
| Figure 5 | code/seeds.py, code/figures.py | results/seed_sweep.json |
| Tables 7, 8, 10 | code/seeds.py, code/mpc.py, ORACLE SCRIPT (see note) | results/seed_sweep.json, mpc_baseline.json, oracle_bounds.json |
| Table 9 | code/seeds.py, code/gate.py | results/seed_sweep.json, gate_selection.json |
| Figure 6 | code/figures_rev.py | figures/ |
| Table 11, Figure 7 | code/upper_rev.py fit_opt | results/surrogate_metrics_rev.json |
| Tables 12, 13, Figure 8 | code/upper_rev.py fit_opt, code/postrev.py | results/pareto_true_rev.csv, representative_fleets_rev.json |
| Table 14 | code/postrev.py | results/idle_sensitivity.csv |
| Table 15, Figure 9 | code/postrev.py | results/sensitivity_rev.json |
| Section 8.6 scale study | code/scale_study.py | results/scale4_front.json |
| Tables 16, 17, Figure 10 | code/explain.py | results/xai_fidelity.json, xai_importance.json, xai_counterfactuals.csv |
| Table 18 | ABLATION SCRIPT (see note) | |

## Reproducibility status and missing artifacts

The public repository does not yet contain the scripts and artifacts that produce
`results/oracle_bounds.json` (perfect foresight bound, Tables 7 and 8),
`results/dqn_models.pkl` and `results/lower_level_results.json` (read by gate.py, upper_rev.py and
explain.py), the `sample_c` surrogate batch, or the reward design ablation of Table 18. Add those
scripts (and fill the two capitalized cells above) so that every principal table can be regenerated.
Also move the .py files into `code/` and create `results/`, as the README paths assume.
