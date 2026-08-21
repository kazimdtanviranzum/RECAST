# RECAST (revised)

RECAST couples two decision levels for sustainable computing infrastructure:

- **Lower level (operational).** Four controllers share one action space and one
  earliest-deadline-first feasibility guard: immediate dispatch, a carbon threshold
  heuristic, a receding-horizon linear program, and a learned deep Q-network policy.
  A validation gate selects among them per grid.
- **Upper level (planning).** A nondominated sorting search over fleet composition
  (three Dell PowerEdge generations plus hot spares) trades total lifecycle carbon
  against supply chain disruption resilience and amortized cost, accelerated by a
  conformally calibrated gradient boosted ensemble surrogate.
- **Explanation layer.** Behavioral permutation importance, counterfactual flip
  points, and decision tree distillation for the controller, plus variable importance
  for the fleet surrogate.

Everything is built on measured public data. Every number, figure and table in the
manuscript is generated from this repository and recorded in
`results/ms_numbers.json`.

## Headline results

- Removing all disruption risk costs a **31.9%** lifecycle carbon premium, rising to
  **38.2%** without power gating. Embodied emissions supply the entire premium.
- Learned scheduling reduces California carbon by **1.77% ± 0.38** over 7 seeds.
  Receding-horizon control reaches **3.39%**, against an **11.47%** perfect
  foresight bound.
- **No controller beats immediate dispatch on three of four grids**, because the
  partial-load energy overhead of deferral exceeds the timing gain. This is a
  structural property of the problem, not a deficiency of any one controller.
- Split conformal calibration lifts interval coverage from **61%** to at or above
  nominal on a disjoint test block, at a **17.7x** search acceleration.

## Data sources

| Dataset | Provides | Origin |
|---|---|---|
| PlanetLab CPU traces | interactive workload | github.com/beloglazov/planetlab-workload-traces |
| CarbonCast | hourly lifecycle grid carbon intensity (CISO, ERCO, DE, SE) | github.com/carbonfirst/CarbonCast |
| Boavizta LCA | non-use-phase carbon, yearly energy, lifetime | github.com/Boavizta/environmental-footprint-data |
| SPECpower ssj2008 | utilization to power curve | distributed with CloudSim |

## Pipeline

```bash
pip install -r requirements.txt

python code/data_prep.py                 # build processed inputs

python code/seeds.py 600                 # resumable multi-seed replication (repeat until "ALL DONE")
python code/mpc.py                       # receding-horizon baseline, H = 6, 12, 24
python code/gate.py                      # validation-gated deployment

python code/upper_rev.py sample_a        # surrogate design, 3 batches
python code/upper_rev.py sample_b
python code/upper_rev.py sample_c
python code/upper_rev.py fit_opt         # fit, calibrate, search, true re-evaluation

python code/postrev.py                   # representative fleets, sensitivity, idle sweep
python code/scale_study.py 4             # scale study
python code/explain.py                   # explanation layer

python code/ms_numbers.py                # consolidate every quoted number
python code/figures.py                   # figures 1 to 5 at 400 dpi
python code/figures_rev.py               # figures 6 to 10 at 400 dpi

```

`seeds.py` takes a time budget in seconds and resumes from
`results/seed_sweep.json`, so the sweep can be completed across several sessions.

## Reproducibility notes

- The availability model is a discrete event simulation using **400 scenarios under
  common random numbers**, so every candidate fleet sees identical disruption
  indicators, lead times and incident times. Equation 12 is unchanged.
- The surrogate design is split three ways. The conformal factor is fitted on the
  calibration block only and coverage is reported on a **disjoint** test block.
- `IDLE_FRAC` in `simulation.py` controls idle power of powered-on unloaded servers.
  0 is perfect power gating, 1 charges measured active idle of 26.7% of peak.
- `VM_SCALE` replicates the workload for the scale study.
- Software: Python 3.12, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1,
  scikit-learn 1.8.0, pymoo 0.6.2, Matplotlib 3.10.8.

## License

Code released under the MIT License. Datasets retain their original licenses.
