"""RECAST explanation layer.
1. Permutation importance of the DQN policy (action agreement drop per feature).
2. Counterfactual carbon intensity flip points for defer decisions.
3. Distillation of the policy into a shallow decision tree with fidelity metrics.
4. Permutation importance of the upper level surrogate objectives."""
import os, json, pickle
import numpy as np
import pandas as pd
from simulation import load_region, ClusterEnv, MLP, policy_of
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FEATS = ["CI_now", "CI_mean_6h", "CI_min_12h", "CI_percentile", "Backlog", "Min_slack",
         "Headroom", "Hour_sin", "Hour_cos", "Capacity"]
REG = "CISO"

models = pickle.load(open(os.path.join(RES, "dqn_models.pkl"), "rb"))
q = MLP([ClusterEnv.F, 64, 64, ClusterEnv.A], np.random.default_rng(0))
q.W = [np.array(w) for w in models[REG]["W"]]; q.b = [np.array(b) for b in models[REG]["b"]]
pol = policy_of(q)
ci = load_region(REG)

# collect on policy states from evaluation weeks
S, A = [], []
for k, wk in enumerate((9, 10, 11, 12)):
    env = ClusterEnv(ci, week_start=wk * 168, seed=900 + k)
    s = env.reset()
    for _ in range(env.T):
        a = pol(s); S.append(s.copy()); A.append(a)
        s, _, d = env.step(a)
        if d: break
S = np.array(S); A = np.array(A)
rng = np.random.default_rng(0)

# 1. permutation importance -----------------------------------------
imp = {}
base_q = q.forward(S)[-1]
for i, f in enumerate(FEATS):
    agrees = []
    for _ in range(10):
        Sp = S.copy(); Sp[:, i] = rng.permutation(Sp[:, i])
        Ap = np.argmax(q.forward(Sp)[-1], 1)
        agrees.append(float((Ap == A).mean()))
    imp[f] = round(1.0 - float(np.mean(agrees)), 4)
json.dump(imp, open(os.path.join(RES, "xai_importance.json"), "w"), indent=1)

# 2. counterfactual flip points -------------------------------------
cf_rows = []
defer_idx = np.where(A <= 2)[0]
for i in defer_idx[:600]:
    s = S[i].copy()
    probe = s.copy(); probe[3] = 0.0          # counterfactual on CI percentile rank
    if pol(probe) < 4:
        continue                              # decision not driven by the carbon rank signal
    lo, hi = 0.0, s[3]
    for _ in range(24):
        mid = (lo + hi) / 2
        sm = s.copy(); sm[3] = mid
        if pol(sm) == 4: lo = mid
        else: hi = mid
    cf_rows.append(dict(pctl_now=round(float(s[3]), 3), flip_pctl=round(lo, 3),
                        ci_now=round(s[0] * 600, 1), backlog=round(s[4] * 800, 1),
                        slack=round(s[5] * 24, 1), action=int(A[i])))
cf = pd.DataFrame(cf_rows)
cf.to_csv(os.path.join(RES, "xai_counterfactuals.csv"), index=False)

# 3. decision tree distillation -------------------------------------
idx = rng.permutation(len(S)); tr, te = idx[:len(S)//2], idx[len(S)//2:]
fid = {}
for depth in (2, 3, 4, 5):
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(S[tr], A[tr])
    fid[depth] = dict(fidelity_train=round(float(t.score(S[tr], A[tr])), 4),
                      fidelity_test=round(float(t.score(S[te], A[te])), 4))
tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(S[tr], A[tr])
rules = export_text(tree, feature_names=FEATS, max_depth=4)
json.dump(dict(fidelity=fid, action_share={int(a): round(float((A == a).mean()), 3) for a in np.unique(A)},
               n_states=len(S), n_cf=len(cf),
               cf_flip_median=float(cf.flip_pctl.median()) if len(cf) else None,
               cf_flip_iqr=[float(cf.flip_pctl.quantile(.25)), float(cf.flip_pctl.quantile(.75))] if len(cf) else None),
          open(os.path.join(RES, "xai_fidelity.json"), "w"), indent=1)
open(os.path.join(RES, "xai_tree_rules.txt"), "w").write(rules)

# 4. surrogate importance -------------------------------------------
def _legacy(name):
    """Files of the first version: results/ if present, else the repository root."""
    p = os.path.join(RES, name)
    return p if os.path.exists(p) else os.path.join(HERE, "..", name)
sur = pickle.load(open(_legacy("surrogate.pkl"), "rb"))
# legacy design of the first version; batch b was not retained, so batch a is used when b is absent
df = pd.concat([pd.read_csv(_legacy(f"upper_samples_{t}.csv")) for t in ("a", "b")
                if os.path.exists(_legacy(f"upper_samples_{t}.csv"))])
X = df[["n1", "n2", "n3", "sp"]].to_numpy(float)
simp = {}
for f in ("f1", "f2", "f3"):
    mu = np.mean([g.predict(X) for g in sur[f]], 0)
    out = {}
    for j, v in enumerate(["n1", "n2", "n3", "spares"]):
        ds = []
        for _ in range(10):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            mp = np.mean([g.predict(Xp) for g in sur[f]], 0)
            ds.append(float(np.sqrt(np.mean((mp - mu) ** 2))))
        out[v] = round(float(np.mean(ds)) / (np.std(mu) + 1e-9), 4)
    simp[f] = out
json.dump(simp, open(os.path.join(RES, "xai_surrogate_importance.json"), "w"), indent=1)
print("importance:", imp)
print("fidelity:", fid)
print("counterfactuals:", len(cf), "median flip pctl", cf.flip_pctl.median() if len(cf) else None)
print("surrogate importance:", json.dumps(simp))
