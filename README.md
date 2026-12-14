# RECAST (revised)

RECAST couples two decision levels for sustainable computing infrastructure:

- **Lower level (operational).** Four controllers share one action space and one
  earliest-deadline-first feasibility guard: immediate dispatch, a carbon threshold
  heuristic, a receding-horizon linear program, and a learned deep Q-network policy.
  A validation gate selects among them per grid.
- **Upper level (planning).** A nondominated sorting search over fleet composition
  (three Dell PowerEdge generations plus hot spares) trades total life cycle carbon
  against supply chain disruption resilience and amortized cost, accelerated by a
  conformally calibrated gradient boosted ensemble surrogate.
- **Explanation layer.** Behavioral permutation importance, counterfactual flip
  points, and decision tree distillation for the controller, plus variable importance
  for the fleet surrogate.

Everything is built on measured public data. `REPRODUCE.md` maps every table and
figure of the manuscript to the script that produces it, and `ms_numbers.py`
consolidates every quoted number into `results/ms_numbers.json`.

## Data sources

| Dataset | Provides | Origin |
|---|---|---|
| PlanetLab CPU traces | interactive workload | github.com/beloglazov/planetlab-workload-traces |
| CarbonCast | hourly life cycle grid carbon intensity (CISO, ERCO, DE, SE) | github.com/carbonfirst/CarbonCast |
| Boavizta LCA | non-use-phase carbon, yearly energy, lifetime | github.com/Boavizta/environmental-footprint-data |
| SPECpower ssj2008 | utilization to power curve | distributed with CloudSim |

## Pipeline

```bash
conda env create -f environment.yml && conda activate recast   # or: pip install -r requirements.txt
# fetch the dataset snapshots into data/ as described in PREPROCESSING.md
bash reproduce.sh
```

`reproduce.sh` runs every stage in order (data preparation, controller training, seed
replication, MPC baselines, perfect foresight bound, reward ablation, surrogate assisted fleet
search, sensitivity, scale and explanation analyses, figures). `REPRODUCE.md` maps each table and
figure to its script and output. The `results/` folder holds the outputs of a complete run.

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
