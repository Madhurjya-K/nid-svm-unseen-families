"""
Kernel SVMs for network intrusion detection on NSL-KDD.
Experiments
  E1  Random in-distribution split vs official KDDTrain+ -> KDDTest+ (protocol gap)
  E2  Per-family recall and known-vs-novel attack recall on KDDTest+
  E3  Decision-threshold calibration (FPR-targeted threshold chosen on validation data)
  E4  Leave-one-attack-family-out (LOFO): emulate zero-day families
  E5  Cost: fit / predict time per kernel
All preprocessing (one-hot + z-score) is fitted ONLY on each training subset (no leakage).
Usage: python nid_svm.py [--n_train 8000] [--seeds 2] [--lofo_n 6000] [--lofo_seeds 1]
"""
import argparse, json, time, warnings
from pathlib import Path
import os
RAW_DIR = None
RAW_COUNTER = 0
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC


COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot",
 "num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations",
 "num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count",
 "serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
 "srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
 "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
 "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
CAT = ["protocol_type", "service", "flag"]
FAMILY = {}
for fam, names in {
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps"}.items():
    for n in names.split():
        FAMILY[n] = fam
FAMILY["normal"] = "Normal"

KERNELS = {  # name -> factory
    "linear":  lambda C: LinearSVC(C=C, dual=False, max_iter=5000),
    "rbf":     lambda C: SVC(kernel="rbf", C=C, gamma="scale", cache_size=1500),
    "poly":    lambda C: SVC(kernel="poly", degree=3, coef0=1, C=C, gamma="scale", cache_size=1500),
    "sigmoid": lambda C: SVC(kernel="sigmoid", coef0=0, C=C, gamma="scale", cache_size=1500),
}


def load():
    tr = pd.read_csv(Path(os.environ.get("NID_DATA", ".")) / "KDDTrain+.txt", names=COLS).drop(columns="difficulty")
    te = pd.read_csv(Path(os.environ.get("NID_DATA", ".")) / "KDDTest+.txt", names=COLS).drop(columns="difficulty")
    for d in (tr, te):
        d["family"] = d["label"].map(FAMILY)
        d["y"] = (d["label"] != "normal").astype(int)
    assert tr["family"].notna().all() and te["family"].notna().all(), "unmapped attack names"
    for d in (tr, te):
        if d.isna().any().any(): raise ValueError("Missing values in NSL-KDD")
        nums = d[[c for c in COLS if c not in CAT + ["label", "difficulty"]]].to_numpy(dtype=float)
        if not np.isfinite(nums).all(): raise ValueError("Nonfinite numeric values")
    return tr, te


def prep():
    num = [c for c in COLS if c not in CAT + ["label", "difficulty"]]
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("n", StandardScaler(), num)])


def strat_sample(df, n, rng, exclude_idx=None):
    pool = df if exclude_idx is None else df.drop(index=exclude_idx)
    # stratify on binary label, keep real class ratio
    parts = [g.sample(min(len(g), int(round(n * len(g) / len(pool)))), random_state=int(rng.integers(1e9)))
             for _, g in pool.groupby("y")]
    return pd.concat(parts)


def fit_model(kernel, C, tr):
    pre = prep().fit(tr.drop(columns=["label", "family", "y"]))
    Xtr = pre.transform(tr.drop(columns=["label", "family", "y"]))
    m = KERNELS[kernel](C)
    t0 = time.time(); m.fit(Xtr, tr["y"]); fit_t = time.time() - t0
    return pre, m, fit_t


def score(pre, m, df):
    X = pre.transform(df.drop(columns=["label", "family", "y"]))
    t0 = time.perf_counter(); s = m.decision_function(X); elapsed = time.perf_counter() - t0
    global RAW_COUNTER
    if RAW_DIR is not None:
        RAW_COUNTER += 1
        np.savez_compressed(Path(RAW_DIR) / f"score_{RAW_COUNTER:04d}.npz", score=s, y=df.y.to_numpy(), row_id=df.index.to_numpy(), family=df.family.to_numpy(dtype=str))
    return s, elapsed


def metrics(y, s, thr=0.0):
    p = (s > thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(acc=(tp + tn) / len(y), detection_rate=rec, fpr=fp / max(fp + tn, 1), precision=prec,
                f1=2 * prec * rec / max(prec + rec, 1e-9), auc=float(roc_auc_score(y, s)))


def main(a):
    tr, te = load()
    rng0 = np.random.default_rng(0)
    known = set(tr["label"].unique())
    te["novel"] = ~te["label"].isin(known) & (te["label"] != "normal")
    out = {"config": vars(a), "data": {
        "train_rows": len(tr), "test_rows": len(te),
        "train_family_counts": tr["family"].value_counts().to_dict(),
        "test_family_counts": te["family"].value_counts().to_dict(),
        "novel_test_attack_types": sorted(te.loc[te.novel, "label"].unique().tolist()),
        "novel_test_rows": int(te.novel.sum()), "test_attack_rows": int((te.y == 1).sum())}}
    print(json.dumps(out["data"], indent=1), flush=True)

    # ---- C selection on a validation set from the TRAIN distribution (seed 0), reported as-is
    Cs = [0.1, 1, 10]
    chosen = {}
    sub = strat_sample(tr, a.n_train, rng0)
    val = strat_sample(tr, 4000, rng0, exclude_idx=sub.index)
    sweep = {}
    for k in KERNELS:
        best = None; sweep[k] = {}
        for C in Cs:
            pre, m, _ = fit_model(k, C, sub)
            s, _ = score(pre, m, val); f1 = metrics(val["y"].values, s)["f1"]
            sweep[k][C] = round(f1, 4)
            if best is None or f1 > best[1]: best = (C, f1)
        chosen[k] = best[0]
        print("C sweep", k, sweep[k], "->", best[0], flush=True)
    out["C_sweep_val_f1"] = sweep; out["chosen_C"] = chosen

    # ---- E1/E2/E3/E5 : repeated over seeds
    rows = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed)
        sub = strat_sample(tr, a.n_train, rng)
        val = strat_sample(tr, 6000, rng, exclude_idx=sub.index)      # in-distribution hold-out
        for k in KERNELS:
            pre, m, fit_t = fit_model(k, chosen[k], sub)
            s_val, _ = score(pre, m, val); s_te, pred_t = score(pre, m, te)
            r = dict(seed=seed, kernel=k, fit_s=round(fit_t, 2), predict_s_per_1k=round(pred_t / len(te) * 1000, 3))
            r["in_dist"] = metrics(val["y"].values, s_val)
            r["official"] = metrics(te["y"].values, s_te)
            # per-family and known/novel detection (recall) at default threshold
            pos = s_te > 0
            r["family_recall"] = {f: float(pos[(te.family == f).values].mean()) for f in ["DoS", "Probe", "R2L", "U2R"]}
            r["known_attack_recall"] = float(pos[((te.y == 1) & ~te.novel).values].mean())
            r["novel_attack_recall"] = float(pos[te.novel.values].mean())
            r["normal_specificity"] = float((~pos[(te.y == 0).values]).mean())
            # E3: threshold giving 5% / 1% FPR on in-distribution validation normals
            sn = s_val[val["y"].values == 0]
            r["threshold"] = {}
            for tag, q in (("fpr5", 95), ("fpr1", 99)):
                thr = float(np.percentile(sn, q))
                mm = metrics(te["y"].values, s_te, thr); mm["thr"] = round(thr, 3)
                posb = s_te > thr
                mm["R2L_recall"] = float(posb[(te.family == "R2L").values].mean())
                mm["U2R_recall"] = float(posb[(te.family == "U2R").values].mean())
                mm["novel_recall"] = float(posb[te.novel.values].mean())
                r["threshold"][tag] = mm
            rows.append(r)
            print(f"seed{seed} {k:8s} in-dist acc {r['in_dist']['acc']:.3f} | official acc {r['official']['acc']:.3f} "
                  f"DR {r['official']['detection_rate']:.3f} FPR {r['official']['fpr']:.3f} AUC {r['official']['auc']:.3f} "
                  f"| fit {fit_t:.1f}s", flush=True)
        # extra: approximate RBF (Nystroem + LinearSVC) trained on the FULL training set (scalability angle)
        if seed == 0:
            t0 = time.time()
            pre = prep().fit(tr.drop(columns=["label", "family", "y"]))
            Xtr = pre.transform(tr.drop(columns=["label", "family", "y"]))
            ny = make_pipeline(Nystroem(kernel="rbf", gamma=0.01, n_components=300, random_state=0),
                               LinearSVC(C=1, dual=False, max_iter=5000)).fit(Xtr, tr["y"])
            fit_t = time.time() - t0
            Xte = pre.transform(te.drop(columns=["label", "family", "y"]))
            s_te = ny.decision_function(Xte); pos = s_te > 0
            out["nystroem_full_train"] = dict(fit_s=round(fit_t, 2), official=metrics(te["y"].values, s_te),
                family_recall={f: float(pos[(te.family == f).values].mean()) for f in ["DoS", "Probe", "R2L", "U2R"]},
                novel_attack_recall=float(pos[te.novel.values].mean()))
            print("nystroem full-train", out["nystroem_full_train"]["official"], flush=True)
    out["runs"] = rows
    json.dump(out, open("results_main.json", "w"), indent=1)

    # ---- E4: Leave-one-attack-family-out (emulated zero-day families), train data only
    lofo = []
    for seed in range(a.lofo_seeds):
        rng = np.random.default_rng(500 + seed)
        for fam in ["DoS", "Probe", "R2L", "U2R"]:
            pool = tr[tr.family != fam]
            sub = strat_sample(pool, a.lofo_n, rng)
            held = tr[tr.family == fam]
            held = held.sample(min(len(held), 3000), random_state=seed)          # held-out family records
            norm = tr[(tr.y == 0)].drop(index=sub.index, errors="ignore").sample(3000, random_state=seed)
            # control: same family but SEEN in training (separate sample, not in the training subset)
            ctrl_pool = tr[tr.family == fam]
            for k in KERNELS:
                pre, m, _ = fit_model(k, chosen[k], sub)
                sh, _ = score(pre, m, held); sn, _ = score(pre, m, norm)
                lofo.append(dict(seed=seed, family=fam, kernel=k, n_held=len(held),
                                 unseen_recall=float((sh > 0).mean()), normal_fpr=float((sn > 0).mean())))
                print("LOFO", fam, k, round(lofo[-1]["unseen_recall"], 3), round(lofo[-1]["normal_fpr"], 3), flush=True)
            # seen-family control with the same kernels (train on all families)
            sub_all = strat_sample(tr, a.lofo_n, rng)
            heldc = ctrl_pool.drop(index=sub_all.index, errors="ignore")
            heldc = heldc.sample(min(len(heldc), 3000), random_state=seed) if len(heldc) > 0 else ctrl_pool.head(0)
            for k in KERNELS:
                pre, m, _ = fit_model(k, chosen[k], sub_all)
                if len(heldc) == 0:
                    rec = float("nan")
                else:
                    sc_, _ = score(pre, m, heldc); rec = float((sc_ > 0).mean())
                lofo.append(dict(seed=seed, family=fam, kernel=k, control_seen_recall=rec, n_ctrl=len(heldc)))
    out["lofo"] = lofo
    json.dump(out, open("results_main.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--lofo_n", type=int, default=6000)
    ap.add_argument("--lofo_seeds", type=int, default=1)
    main(ap.parse_args())
