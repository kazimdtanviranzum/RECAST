# Table and figure to script map

Run `bash reproduce.sh` from the repository root after completing Step 1 of PREPROCESSING.md.
The driver copies the scripts into `code/` (the layout they expect), runs every stage in order and
writes all outputs to `results/` and `figures/`. All numbers quoted in the manuscript are
consolidated in `results/ms_numbers.json` by `ms_numbers.py`. The files in `results/` of this
repository are the outputs of such a run.

| Manuscript item | Script | Output file(s) |
|---|---|---|
| Table 3 | (dataset inventory) | PREPROCESSING.md |
| Table 4, Figure 2 | data_prep.py, figures.py | data/processed/ci_summary.json, ci_<REGION>_2021Q3.csv |
| Table 5, Figures 3, 4 | data_prep.py, figures.py | data/processed/server_lca.csv, specpower_tables.json |
| Table 6 | (environment) | requirements.txt, environment.yml |
| Figure 1 | fig1_framework_rev.py | figures/fig1_framework.png |
| Figure 5 | train_lower.py, figures.py | results/training_curves.json, dqn_models.pkl |
| Tables 7, 8 (controllers) | seeds.py, mpc.py | results/seed_sweep.json, mpc_baseline.json |
| Tables 7, 8 (perfect foresight bound) | oracle.py | results/oracle_bounds.json |
| Table 9 | seeds.py | results/seed_sweep.json |
| Table 10 | seeds.py, mpc.py | results/seed_sweep.json, mpc_baseline.json |
| Figure 6 | fig6_operational_rev.py | figures/fig6_operational.png |
| Table 11 | upper_rev.py fit_opt | results/surrogate_metrics_rev.json |
| Tables 12, 13, Figure 7 | upper_rev.py, postrev.py, figures_rev.py | results/rev_samples_{a,b,c}.csv, pareto_true_rev.csv, representative_fleets_rev.json |
| Table 14 | idle_study.py | results/idle_sensitivity.csv |
| Table 15, Figure 9 | postrev.py, figures_rev.py | results/sensitivity_rev.json |
| Figure 8 | upper_rev.py fit_opt, figures_rev.py | results/surrogate_metrics_rev.json |
| Section 8.6 scale study | scale_study.py | results/scale4_front.json, scale_study.csv |
| Tables 16, 17, Figure 10 | explain.py, figures_rev.py | results/xai_fidelity.json, xai_importance.json, xai_counterfactuals.csv, xai_tree_rules.txt |
| Table 18 | ablation.py, seeds.py | results/ablation.json |

## Verification

The release was checked by a complete run from the public data in a fresh environment with the
pinned versions of Table 6 (Python 3.12.3). Tables 4, 5 and 7 to 18 were reproduced exactly,
including every seed of the replication and all 21 plans of Table 13. The deployed California
controller (seed 11) regenerates `rev_samples_a.csv` and `rev_samples_b.csv` value for value.

## Notes

- Wall clock times depend on the hardware. The `eval_s` column of the design batches, and
  therefore the 17.7 fold speedup of Section 8.4, were measured on the authors' computer; a
  faster machine gives a different factor (for example 18.1 fold in the verification run).
- `seeds.py` trains 7 seeds on California and Germany, 2 on Texas and 3 on Sweden
  (`SEED_COUNT`), the configuration reported in Table 8.
- The right panel of Figure 10 uses the design of the first version (`upper_samples_a.csv`,
  `surrogate.pkl`); it supports a figure only and no number in the text.
