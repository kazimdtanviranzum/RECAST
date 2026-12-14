# Dataset preprocessing

All inputs are public. The snapshots below are the ones against which Tables 4 and 5 of the
manuscript were verified during revision.

| Dataset | Repository | Snapshot (commit) | Files used |
|---|---|---|---|
| PlanetLab CPU traces | https://github.com/beloglazov/planetlab-workload-traces | 344ffdb | ten day folders `20110303` ... `20110420` |
| CarbonCast | https://github.com/carbonfirst/CarbonCast | 12d6989 | `data/<REGION>/<REGION>_lifecycle_emissions.csv` for CISO, ERCO, DE, SE |
| Boavizta footprint data | https://github.com/Boavizta/environmental-footprint-data | 61323eb | `boavizta-data-us.csv` |
| SPECpower ssj2008 | tabulated in CloudSim (`PowerModelSpecPowerIbmX3550XeonX5670`) | n/a | embedded in `code/data_prep.py` |

## Step 1. Fetch the raw data into `data/`

```bash
mkdir -p data && cd data
git clone https://github.com/beloglazov/planetlab-workload-traces planetlab_repo
git -C planetlab_repo checkout 344ffdb
mkdir -p planetlab && cp -r planetlab_repo/2011* planetlab/

git clone https://github.com/carbonfirst/CarbonCast
git -C CarbonCast checkout 12d6989

git clone https://github.com/Boavizta/environmental-footprint-data boavizta_repo
git -C boavizta_repo checkout 61323eb
cp boavizta_repo/boavizta-data-us.csv boavizta.csv
cd ..
```

Expected layout:

```
data/planetlab/20110303/... (10 day folders, one file per VM, 288 five minute samples)
data/CarbonCast/data/CISO/CISO_lifecycle_emissions.csv   (and ERCO, DE, SE)
data/boavizta.csv
```

## Step 2. Convert to model inputs

```bash
python code/data_prep.py
```

What the script does (Section 4 of the manuscript):

1. **PlanetLab.** For each of the ten days, shuffles the trace files with seed 42, keeps the first
   300 files with 288 samples that are not all zero, averages each to 24 hourly values and divides
   by 100 (fraction of one core). The ten days are tiled into a 14 day matrix of shape (300, 336).
   Outputs `data/processed/planetlab_hourly_300vm.csv` and `interactive_util_14d.npy`.
2. **CarbonCast.** Keeps hours from 2021-07-01 00:00 to 2021-09-30 23:00 UTC (2208 hours per
   region). Outputs `ci_<REGION>_2021Q3.csv` and `ci_summary.json`.
3. **Boavizta.** Keeps Dell PowerEdge R240, R640 and R740 and computes the non use phase carbon as
   `gwp_total * (1 - gwp_use_ratio)`. Outputs `server_lca.csv`.
4. **SPECpower.** Writes the eleven point power tables to `specpower_tables.json`.

## Step 3. Check against the manuscript

| Check | Expected value |
|---|---|
| `ci_summary.json`, CISO mean / std / p5 / p95 | 280.6 / 59.7 / 171.4 / 362.5 gCO2e/kWh (Table 4) |
| `ci_summary.json`, SE mean / std | 36.2 / 3.0 gCO2e/kWh (Table 4) |
| `server_lca.csv`, embodied_kg R240 / R640 / R740 | 1194.0 / 1314.1 / 1356.5 kgCO2e (Table 5) |
| `server_lca.csv`, yearly_tec R240 / R640 / R740 | 980.7 / 1760.3 / 1760.3 kWh (Table 5) |
