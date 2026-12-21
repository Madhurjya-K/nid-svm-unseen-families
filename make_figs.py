import matplotlib
matplotlib.use('Agg')
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
Path('figs').mkdir(exist_ok=True)
def export(path,dpi=240):
    plt.savefig(path,dpi=dpi,bbox_inches='tight')
    plt.savefig(str(Path(path).with_suffix('.svg')),bbox_inches='tight')
    plt.savefig(str(Path(path).with_suffix('.pdf')),bbox_inches='tight')
R = json.load(open("results_main.json")); runs = R["runs"]
K = ["linear","rbf","poly","sigmoid"]; KN = {"linear":"Linear","rbf":"RBF","poly":"Poly (d=3)","sigmoid":"Sigmoid"}
col = {"linear":"#7f8c8d","rbf":"#1a2b4c","poly":"#2e86c1","sigmoid":"#c0392b"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
def g(k,f): return np.array([f(x) for x in runs if x["kernel"]==k])

# Fig1 protocol gap
fig,ax=plt.subplots(figsize=(5.2,3.2)); w=0.36; x=np.arange(4)
a=[g(k,lambda r:r["in_dist"]["acc"]) for k in K]; b=[g(k,lambda r:r["official"]["acc"]) for k in K]
ax.bar(x-w/2,[v.mean() for v in a],w,yerr=[v.std() for v in a],label="Random hold-out (KDDTrain+)",color="#2e86c1",capsize=2)
ax.bar(x+w/2,[v.mean() for v in b],w,yerr=[v.std() for v in b],label="Official KDDTest+",color="#c0392b",capsize=2)
for i,(u,v) in enumerate(zip(a,b)):
    ax.text(i-w/2,u.mean()+0.012,f"{u.mean():.3f}",ha="center",fontsize=7); ax.text(i+w/2,v.mean()+0.012,f"{v.mean():.3f}",ha="center",fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([KN[k] for k in K]); ax.set_ylim(0,1.14); ax.set_ylabel("Accuracy"); ax.legend(loc="upper center",fontsize=7,frameon=False,ncol=2)
plt.tight_layout(); export("figs/fig1_protocol_gap.png",dpi=200); plt.close()

# Fig2 per-family recall (official split, default threshold)
fams=["DoS","Probe","R2L","U2R"]; fig,ax=plt.subplots(figsize=(5.6,3.2)); w=0.2
for i,k in enumerate(K):
    m=[g(k,lambda r,f=f:r["family_recall"][f]).mean() for f in fams]; s=[g(k,lambda r,f=f:r["family_recall"][f]).std() for f in fams]
    ax.bar(np.arange(4)+(i-1.5)*w,m,w,yerr=s,label=KN[k],color=col[k],capsize=1.5)
ax.set_xticks(range(4)); ax.set_xticklabels(fams); ax.set_ylabel("Recall on KDDTest+"); ax.set_ylim(0,1); ax.legend(fontsize=7,frameon=False,ncol=4,loc="upper right")
plt.tight_layout(); export("figs/fig2_family_recall.png",dpi=200); plt.close()

# Fig3 LOFO unseen vs seen
L=pd.DataFrame(R["lofo"]); u=L[L.unseen_recall.notna()].groupby(["kernel","family"]).unseen_recall.mean().unstack().loc[K,fams]
c=L[L.control_seen_recall.notna()].groupby(["kernel","family"]).control_seen_recall.mean().unstack().loc[K,fams]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.7))
for ax,d,t in zip(axs,[c,u],["Family SEEN in training","Family HELD OUT (zero-day)"]):
    sns.heatmap(d.rename(index=KN),annot=True,fmt=".2f",cmap="YlGnBu",vmin=0,vmax=1,cbar=False,ax=ax,annot_kws={"size":8}); ax.set_title(t,fontsize=8.5); ax.set_ylabel(""); ax.set_xlabel("")
plt.tight_layout(); export("figs/fig3_lofo.png",dpi=200); plt.close()

# Fig4 threshold trade-off (DR vs FPR on KDDTest+)
fig,ax=plt.subplots(figsize=(4.6,3.4)); mk={"default":"o","fpr5":"s","fpr1":"^"}
for k in ["linear","rbf","poly"]:
    pts={"default":(g(k,lambda r:r["official"]["fpr"]).mean(),g(k,lambda r:r["official"]["detection_rate"]).mean())}
    for t in ["fpr5","fpr1"]: pts[t]=(g(k,lambda r,t=t:r["threshold"][t]["fpr"]).mean(),g(k,lambda r,t=t:r["threshold"][t]["detection_rate"]).mean())
    xs=[pts[t][0] for t in ["default","fpr1","fpr5"]]; ys=[pts[t][1] for t in ["default","fpr1","fpr5"]]
    ax.plot(xs,ys,color=col[k],alpha=0.5,lw=1)
    for t,(fx,fy) in pts.items(): ax.scatter(fx,fy,marker=mk[t],color=col[k],s=38,label=f"{KN[k]} – {t}" if False else None)
    ax.text(pts["fpr5"][0]+0.003,pts["fpr5"][1],KN[k],color=col[k],fontsize=8)
ax.axvline(0.05,ls=":",color="k",lw=0.8); ax.text(0.05,0.02,"5% target",transform=ax.get_xaxis_transform(),rotation=90,va="bottom",fontsize=7)
ax.scatter([],[],marker="o",color="k",label="default thr (0)"); ax.scatter([],[],marker="^",color="k",label="thr for 1% val-FPR"); ax.scatter([],[],marker="s",color="k",label="thr for 5% val-FPR")
ax.set_xlabel("False-positive rate on KDDTest+"); ax.set_ylabel("Attack detection rate on KDDTest+"); ax.legend(fontsize=7,frameon=False,loc="lower right")
plt.tight_layout(); export("figs/fig4_threshold.png",dpi=200); plt.close()

# Fig5 RBF sensitivity
S=pd.read_csv("sensitivity_rbf.csv"); fig,axs=plt.subplots(1,4,figsize=(8.2,2.4))
for ax,f in zip(axs,fams):
    d=S[S.family==f].groupby(["C","gamma_mult"]).unseen_recall.mean().unstack()
    sns.heatmap(d,annot=True,fmt=".2f",cmap="YlGnBu",vmin=0,vmax=1,cbar=False,ax=ax,annot_kws={"size":7}); ax.set_title(f,fontsize=8.5); ax.set_xlabel("γ / γscale"); ax.set_ylabel("C" if f=="DoS" else "")
plt.tight_layout(); export("figs/fig5_rbf_sensitivity.png",dpi=200); plt.close()
print("ok")
