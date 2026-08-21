"""
RECAST: data preparation.
Processes three real public datasets into model ready inputs:
1. PlanetLab CPU utilization traces (Beloglazov and Buyya, 10 days, 5 min samples)
   https://github.com/beloglazov/planetlab-workload-traces
2. CarbonCast hourly lifecycle grid carbon intensity (Maji, Shenoy, Sitaraman, ACM e-Energy 2022)
   https://github.com/carbonfirst/CarbonCast   regions: CISO, ERCO, DE, SE
3. Boavizta manufacturer LCA dataset (embodied carbon of Dell PowerEdge servers)
   https://github.com/Boavizta/environmental-footprint-data
Outputs CSVs under data/processed/.
"""
import os, glob, json
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
BASE = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(BASE, "processed")
os.makedirs(OUT, exist_ok=True)

# ---------------- 1. PlanetLab workload ----------------
# Each trace file: 288 CPU utilization samples (percent) at 5 min resolution for one VM over 24 h.
# We use all 10 trace days, aggregate to hourly means, and select N_VM VMs per day.
N_VM = 300
days = sorted(d for d in os.listdir(os.path.join(BASE, "planetlab")) if d.startswith("2011"))
profiles = []   # rows: day, vm, h0..h23
for day in days:
    files = sorted(glob.glob(os.path.join(BASE, "planetlab", day, "*")))
    RNG.shuffle(files)
    kept = 0
    for f in files:
        try:
            u = np.loadtxt(f)
        except Exception:
            continue
        if u.size != 288 or np.all(u == 0):
            continue
        hourly = u.reshape(24, 12).mean(axis=1) / 100.0   # fraction of one core equivalent
        profiles.append([day, os.path.basename(f)] + list(np.round(hourly, 4)))
        kept += 1
        if kept >= N_VM:
            break
cols = ["day", "vm"] + [f"h{h}" for h in range(24)]
wl = pd.DataFrame(profiles, columns=cols)
wl.to_csv(os.path.join(OUT, "planetlab_hourly_300vm.csv"), index=False)

# 14 day interactive utilization matrix (VMs x hours) built by tiling the 10 real days
U = []
for i in range(14):
    day = days[i % len(days)]
    sub = wl[wl.day == day].iloc[:N_VM, 2:].to_numpy(float)
    U.append(sub)
U = np.concatenate(U, axis=1)          # (300, 336)
np.save(os.path.join(OUT, "interactive_util_14d.npy"), U)

# ---------------- 2. Carbon intensity ----------------
def load_ci(region):
    p = os.path.join(BASE, "CarbonCast", "data", region, f"{region}_lifecycle_emissions.csv")
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    tcol = [c for c in df.columns if "time" in c.lower()][0]
    df["t"] = pd.to_datetime(df[tcol])
    df = df[["t", "carbon_intensity"]].dropna()
    df = df[(df.t >= "2021-07-01") & (df.t < "2021-10-01")].reset_index(drop=True)
    return df

regions = ["CISO", "ERCO", "DE", "SE"]
ci = {}
for r in regions:
    d = load_ci(r)
    ci[r] = d
    d.to_csv(os.path.join(OUT, f"ci_{r}_2021Q3.csv"), index=False)
summary = {r: dict(mean=float(d.carbon_intensity.mean()),
                   std=float(d.carbon_intensity.std()),
                   p5=float(d.carbon_intensity.quantile(.05)),
                   p95=float(d.carbon_intensity.quantile(.95)),
                   n=len(d)) for r, d in ci.items()}
json.dump(summary, open(os.path.join(OUT, "ci_summary.json"), "w"), indent=1)

# ---------------- 3. Server catalog ----------------
# Power: measured SPECpower ssj2008 tables at 0..100 percent load (CloudSim source, real measurements)
spec_shapes = {
    "IBM_x3550M3_X5670": [66, 107, 120, 131, 143, 156, 173, 191, 211, 229, 247],
    "HP_ML110G5":        [93.7, 97, 101, 105, 110, 116, 121, 125, 129, 133, 135],
    "HP_ML110G4":        [86, 89.4, 92.6, 96, 99.5, 102, 106, 108, 112, 114, 117],
}
json.dump(spec_shapes, open(os.path.join(OUT, "specpower_tables.json"), "w"), indent=1)

# Boavizta manufacturer LCA rows (Dell PowerEdge). yearly_tec in kWh per year at the
# assumed duty profile in the Dell reports; gwp_total in kgCO2e over 4 year lifetime.
boa = pd.read_csv(os.path.join(BASE, "boavizta.csv"))
rows = boa[(boa.manufacturer == "Dell") & (boa.name.isin(
    ["PowerEdge R240", "PowerEdge R640", "PowerEdge R740"]))][
    ["name", "gwp_total", "gwp_use_ratio", "gwp_manufacturing_ratio", "yearly_tec", "lifetime"]]
rows = rows.drop_duplicates("name").reset_index(drop=True)
rows["embodied_kg"] = rows.gwp_total * (1 - rows.gwp_use_ratio)   # non use phase share
rows.to_csv(os.path.join(OUT, "server_lca.csv"), index=False)

print("workload:", U.shape, "days:", len(days))
print(json.dumps(summary, indent=1))
print(rows.to_string())
