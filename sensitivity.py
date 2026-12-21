"""E6: is RBF's poor unseen-family recall just a hyper-parameter artefact? LOFO sweep over C and gamma."""
import json, numpy as np, pandas as pd
from sklearn.svm import SVC
import nid_svm as N

tr, te = N.load()
res = []
import os
for seed in range(int(os.environ.get("NID_SENS_SEEDS", "2"))):
    rng = np.random.default_rng(900 + seed)
    for fam in ["DoS", "Probe", "R2L", "U2R"]:
        sub = N.strat_sample(tr[tr.family != fam], int(os.environ.get("NID_LOFO_N", "5000")), rng)
        held = tr[tr.family == fam]; held = held.sample(min(len(held), 3000), random_state=seed)
        norm = tr[tr.y == 0].drop(index=sub.index, errors="ignore").sample(3000, random_state=seed)
        pre = N.prep().fit(sub.drop(columns=["label", "family", "y"]))
        Xs = pre.transform(sub.drop(columns=["label", "family", "y"])); Xh = pre.transform(held.drop(columns=["label", "family", "y"]))
        Xn = pre.transform(norm.drop(columns=["label", "family", "y"]))
        g0 = 1.0 / (Xs.shape[1] * Xs.var())          # sklearn's gamma='scale'
        for C in [0.1, 1, 10, 100]:
            for gm in [0.1, 1, 10]:
                m = SVC(kernel="rbf", C=C, gamma=g0 * gm, cache_size=1500).fit(Xs, sub["y"])
                res.append(dict(seed=seed, family=fam, C=C, gamma_mult=gm,
                                unseen_recall=float((m.decision_function(Xh) > 0).mean()),
                                normal_fpr=float((m.decision_function(Xn) > 0).mean())))
df = pd.DataFrame(res); df.to_csv("sensitivity_rbf.csv", index=False)
g = df.groupby(["family", "C", "gamma_mult"]).agg(recall=("unseen_recall", "mean"), fpr=("normal_fpr", "mean")).round(3)
print(g.unstack("gamma_mult").to_string())
print("\nbest/worst RBF config per family (mean unseen recall):")
for f, d in df.groupby("family"):
    a = d.groupby(["C", "gamma_mult"]).unseen_recall.mean()
    print(f, "min", a.min().round(3), "max", a.max().round(3), "argmax", a.idxmax())
