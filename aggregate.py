import json, numpy as np, pandas as pd
R = json.load(open("results_main.json"))
runs = R["runs"]
K = ["linear","rbf","poly","sigmoid"]
def ms(v): return f"{np.mean(v):.3f}±{np.std(v):.3f}"
print("DATA", R["data"]["train_family_counts"], R["data"]["test_family_counts"], R["data"]["novel_test_rows"], R["data"]["test_attack_rows"])
print("chosen C", R["chosen_C"])
print("\n== E1 protocol gap / E2")
for k in K:
    r=[x for x in runs if x["kernel"]==k]
    print(k, "indist acc", ms([x["in_dist"]["acc"] for x in r]), "| official acc", ms([x["official"]["acc"] for x in r]),
          "DR", ms([x["official"]["detection_rate"] for x in r]), "FPR", ms([x["official"]["fpr"] for x in r]),
          "F1", ms([x["official"]["f1"] for x in r]), "AUC", ms([x["official"]["auc"] for x in r]),
          "| fit", np.mean([x["fit_s"] for x in r]), "pred/1k", np.mean([x["predict_s_per_1k"] for x in r]))
print("\n== family recall (default thr), known/novel")
for k in K:
    r=[x for x in runs if x["kernel"]==k]
    print(k, {f: round(np.mean([x["family_recall"][f] for x in r]),3) for f in ["DoS","Probe","R2L","U2R"]},
          "known", round(np.mean([x["known_attack_recall"] for x in r]),3), "novel", round(np.mean([x["novel_attack_recall"] for x in r]),3),
          "spec", round(np.mean([x["normal_specificity"] for x in r]),3))
print("\n== E3 thresholds")
for tag in ["fpr5","fpr1"]:
    for k in K:
        r=[x["threshold"][tag] for x in runs if x["kernel"]==k]
        print(tag,k,"DR",ms([x["detection_rate"] for x in r]),"FPR",ms([x["fpr"] for x in r]),"acc",ms([x["acc"] for x in r]),
              "R2L",round(np.mean([x["R2L_recall"] for x in r]),3),"U2R",round(np.mean([x["U2R_recall"] for x in r]),3),"novel",round(np.mean([x["novel_recall"] for x in r]),3))
print("\n== nystroem", R["nystroem_full_train"])
print("\n== LOFO")
L = pd.DataFrame(R["lofo"])
u = L[L.unseen_recall.notna()].groupby(["family","kernel"]).agg(unseen=("unseen_recall","mean"),fpr=("normal_fpr","mean"),n=("n_held","first"))
c = L[L.control_seen_recall.notna()].groupby(["family","kernel"]).agg(seen=("control_seen_recall","mean"),nctrl=("n_ctrl","first"))
print(u.join(c).round(3).to_string())
