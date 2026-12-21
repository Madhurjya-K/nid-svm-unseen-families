"""Extensions E7--E9. See docs/protocol_decisions.md for unresolved manuscript details."""
import json,time,os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.svm import SVC,LinearSVC,OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,f1_score
from scipy.stats import wilcoxon
import nid_svm as N
FAMS=['DoS','Probe','R2L','U2R'];KS=list(N.KERNELS);SELECT_SEEDS=[2100,2101,2102];EVAL_SEEDS=[2200,2201,2202];REPLICATION_SEEDS=list(range(3100,3110))

def data():
    tr,te=N.load();te['novel']=~te.label.isin(set(tr.label))&(te.y==1);return tr,te

def grid(k):return [(c,g) for c in [.1,1,10,100] for g in ([1] if k=='linear' else [.03,.1,.3,1,3,10])]

def model(k,c=1,g=1,seed=0):
    if k=='linear':return LinearSVC(C=c,dual=False,max_iter=5000,random_state=seed)
    if k in ['rbf','poly','sigmoid']:return SVC(kernel=k,C=c,gamma=g,degree=3,coef0=1 if k=='poly' else 0,cache_size=512)
    if k=='logistic':return LogisticRegression(C=1,max_iter=2000,random_state=seed)
    if k=='random_forest':return RandomForestClassifier(n_estimators=300,max_features='sqrt',random_state=seed,n_jobs=1)
    if k=='gradient_boosting':return HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,random_state=seed)
    if k=='mlp':return MLPClassifier(hidden_layer_sizes=(100,),activation='relu',solver='adam',max_iter=300,random_state=seed)
    if k=='one_class':return OneClassSVM(kernel='rbf',gamma='scale',nu=.05,cache_size=512)
    raise ValueError(k)

def prepare(sub,*evals):
    pre=N.prep().fit(sub);x=pre.transform(sub);return x,[pre.transform(e) for e in evals]

def fit_scores(k,c,g,sub,evals,seed):
    x,xx=prepare(sub,*evals);m=model(k,c,g/(x.shape[1]*x.var()) if k in ['rbf','poly','sigmoid'] else g,seed)
    t=time.perf_counter();m.fit(x[sub.y.values==0] if k=='one_class' else x,None if k=='one_class' else sub.y);fit=time.perf_counter()-t
    scores=[]
    for z in xx:
        if k=='random_forest':s=m.predict_proba(z)[:,1]-.5
        else:s=m.decision_function(z) if hasattr(m,'decision_function') else m.predict_proba(z)[:,1]-.5
        scores.append(-s if k=='one_class' else s)
    return scores,fit

def lofo(pool,fam,seed,n=5000):
    rng=np.random.default_rng(seed);sub=N.strat_sample(pool[pool.family!=fam],n,rng);held=pool[pool.family==fam].sample(min(3000,sum(pool.family==fam)),random_state=seed);norm=pool[pool.y==0].drop(index=sub.index,errors='ignore').sample(3000,random_state=seed)
    assert not set(sub.index)&(set(held.index)|set(norm.index));assert fam not in set(sub.family)
    return sub,held,norm

def matched_threshold(scores,alpha):
    # Smallest observed threshold whose strict exceedance count is <= floor(alpha*n).
    s=np.sort(np.asarray(scores));k=int(np.floor(alpha*len(s)));return float(s[max(0,len(s)-k-1)])

def detail(df,s,thr=0):
    d=N.metrics(df.y.values,s,thr);pos=s>thr
    d.update({f:float(pos[(df.family==f).values].mean()) for f in FAMS if (df.family==f).any()})
    if 'novel' in df:
        d['novel']=float(pos[df.novel.values].mean());d['known']=float(pos[((df.y==1)&~df.novel).values].mean())
    return d

def candidate_scores(k,x,y,xh,yh,xn,seed):
    rows=[];g0=1/(x.shape[1]*x.var())
    for c,g in grid(k):
        m=model(k,c,g*g0,seed);m.fit(x,y);s=m.decision_function(xh)
        if xn is None:value=f1_score(yh,s>0,zero_division=0)
        else:value=.5*(np.mean(s>0)+np.mean(m.decision_function(xn)<=0))
        rows.append({'kernel':k,'C':c,'gamma_mult':g,'value':float(value),'solver_iterations':int(np.max(np.atleast_1d(m.n_iter_))),'iteration_cap_reached':bool(k=='linear' and int(np.max(np.atleast_1d(m.n_iter_)))>=5000)})
    return rows

def selection_task(pool,scope,rule,seed,fam):
    if rule=='ID':
        rng=np.random.default_rng(seed);sub=N.strat_sample(pool,5000,rng);held=N.strat_sample(pool,3000,rng,sub.index);norm=None
    else:sub,held,norm=lofo(pool,fam,seed)
    if scope!='all':assert scope not in set(sub.family)|set(held.family)|(set(norm.family) if norm is not None else set())
    x,xx=prepare(sub,held,*([norm] if norm is not None else []));result=[]
    for k in KS:
        for r in candidate_scores(k,x,sub.y.values,xx[0],held.y.values,xx[1] if norm is not None else None,seed):r.update(scope=scope,rule=rule,seed=seed,inner_family=fam or 'ID');result.append(r)
    return result

def e7(out):
    tr,te=data();cache=out/'e7_selection_parts';cache.mkdir(exist_ok=True);rows=[]
    # Each part checkpoints one complete fold. Two workers avoid uncontrolled BLAS parallelism.
    from joblib import Parallel,delayed
    tasks=[]
    for scope in ['all']+FAMS:
        pool=tr if scope=='all' else tr[tr.family!=scope]
        for rule in ['ID','FA']:
            for seed in SELECT_SEEDS:
                for fam in ([None] if rule=='ID' else [f for f in FAMS if f!=scope]):
                    filename=cache/f'{scope}_{rule}_{seed}_{fam}.json'
                    if filename.exists():rows.extend(json.loads(filename.read_text()))
                    else:tasks.append((pool,scope,rule,seed,fam,str(filename)))
    def work(pool,scope,rule,seed,fam,filename):
        result=selection_task(pool,scope,rule,seed,fam);Path(filename).write_text(json.dumps(result));return result
    for result in Parallel(n_jobs=int(os.environ.get('NID_WORKERS','2')),return_as='generator')(delayed(work)(*t) for t in tasks):rows.extend(result);print('selection fold finished',len(rows),flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'e7_candidates.csv',index=False)
    selected=[]
    for (scope,rule,k),d in df.groupby(['scope','rule','kernel'],sort=False):
        # group mean weights each seed and each inner family equally; deterministic grid-order tie break.
        means=d.groupby(['C','gamma_mult'],sort=True).value.mean();c,g=means.idxmax();selected.append(dict(scope=scope,rule=rule,kernel=k,C=float(c),gamma_mult=float(g),selection_score=float(means.max())))
    pd.DataFrame(selected).to_csv(out/'e7_selected.csv',index=False);official=[];nested=[];scores_dir=out/'e7_scores';scores_dir.mkdir(exist_ok=True)
    for r in selected:
        k=r['kernel'];scope=r['scope']
        for i,seed in enumerate(([100,101,102] if scope=='all' else EVAL_SEEDS)):
            if scope=='all':
                sub=N.strat_sample(tr,8000,np.random.default_rng(seed));ss,fit=fit_scores(k,r['C'],r['gamma_mult'],sub,[te],seed);s=ss[0]
                row={**r,'seed':seed,**detail(te,s),'fit_s':fit}
                for alpha in [.05,.01]:
                    t=matched_threshold(s[te.y.values==0],alpha);row[f'DR_matched_{alpha}']=float(np.mean(s[te.y.values==1]>t));row[f'FPR_matched_{alpha}']=float(np.mean(s[te.y.values==0]>t))
                official.append(row);np.savez_compressed(scores_dir/f"{r['rule']}_{k}_{seed}.npz",score=s,y=te.y.values)
            else:
                sub,h,n=lofo(tr,scope,seed);ss,fit=fit_scores(k,r['C'],r['gamma_mult'],sub,[h,n],seed);nested.append({**r,'seed':seed,'held_recall':float(np.mean(ss[0]>0)),'normal_fpr':float(np.mean(ss[1]>0)),'fit_s':fit})
    pd.DataFrame(official).to_csv(out/'e7_official.csv',index=False);pd.DataFrame(nested).to_csv(out/'e7_nested.csv',index=False)

def e8(out):
    tr,te=data();chosen=json.loads((out/'results_main.json').read_text())['chosen_C'];selected=pd.read_csv(out/'e7_selected.csv');rows=[];normidx=np.where(te.y.values==0)[0]
    for setting in ['Default','FA']:
        for k in KS:
            for seed in [100,101,102]:
                sub=N.strat_sample(tr,8000,np.random.default_rng(seed))
                if setting=='FA':
                    r=selected[(selected.scope=='all')&(selected.rule=='FA')&(selected.kernel==k)].iloc[0];c,g=r.C,r.gamma_mult
                else:c,g=chosen[k],1
                ss,_=fit_scores(k,c,g,sub,[te],seed);s=ss[0]
                for m in [25,50,100,200,500,1000,2000]:
                    # Shared draws across models support paired comparisons, independent RNG stream per (seed,m,draw).
                    for draw in range(50):
                        rng=np.random.default_rng(np.random.SeedSequence([4100,seed,m,draw]));cal=rng.choice(normidx,m,replace=False);mask=np.ones(len(te),bool);mask[cal]=False
                        assert not set(cal)&set(np.flatnonzero(mask));assert np.all(te.y.values[cal]==0)
                        for alpha in [.05,.01]:
                            thr=float(np.quantile(s[cal],1-alpha,method='linear'));d=detail(te.loc[mask],s[mask],thr)
                            rows.append(dict(setting=setting,kernel=k,seed=seed,m=m,draw=draw,alpha=alpha,threshold=thr,calibration_n=m,evaluation_n=int(mask.sum()),**d))
    pd.DataFrame(rows).to_csv(out/'e8_recalibration.csv',index=False)

def holm(p):
    p=np.asarray(p);order=np.argsort(p);adj=np.empty(len(p));adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));return adj

def e9(out):
    tr,te=data();chosen=json.loads((out/'results_main.json').read_text())['chosen_C'];detectors=KS+['logistic','random_forest','gradient_boosting','mlp','one_class'];official=[];heldrows=[];types=[];scoresdir=out/'e9_scores';scoresdir.mkdir(exist_ok=True)
    for seed in REPLICATION_SEEDS:
        rng=np.random.default_rng(seed);sub=N.strat_sample(tr,8000,rng);val=N.strat_sample(tr,6000,rng,sub.index)
        for k in detectors:
            ss,fit=fit_scores(k,chosen.get(k,1),1,sub,[val,te],seed);sv,s=ss;row={'seed':seed,'detector':k,'fit_s':fit,'holdout_acc':N.metrics(val.y.values,sv)['acc'],**detail(te,s)}
            for alpha in [.05,.01]:
                thr=np.quantile(sv[val.y.values==0],1-alpha);row[f'transferred_FPR_{alpha}']=float(np.mean(s[te.y.values==0]>thr));t=matched_threshold(s[te.y.values==0],alpha);row[f'DR_matched_{alpha}']=float(np.mean(s[te.y.values==1]>t));row[f'FPR_matched_{alpha}']=float(np.mean(s[te.y.values==0]>t))
            official.append(row);np.savez_compressed(scoresdir/f'{k}_{seed}.npz',score=s,holdout_score=sv,holdout_y=val.y.values,y=te.y.values)
            for label,d in te[te.y==1].groupby('label'):types.append(dict(seed=seed,detector=k,label=label,n=len(d),novel=bool(d.novel.iloc[0]),recall=float(np.mean(s[te.index.get_indexer(d.index)]>0))))
        for fam in FAMS:
            sub,h,n=lofo(tr,fam,seed);ev=pd.concat([h,n]);
            for k in detectors:
                ss,fit=fit_scores(k,chosen.get(k,1),1,sub,[ev],seed);s=ss[0];thr=matched_threshold(s[len(h):],.05);heldrows.append(dict(seed=seed,detector=k,family=fam,held_recall=float(np.mean(s[:len(h)]>0)),normal_fpr=float(np.mean(s[len(h):]>0)),matched_recall=float(np.mean(s[:len(h)]>thr)),matched_fpr=float(np.mean(s[len(h):]>thr)),auc=roc_auc_score(ev.y,s),fit_s=fit))
        pd.DataFrame(official).to_csv(out/'e9_official.csv',index=False);pd.DataFrame(heldrows).to_csv(out/'e9_lofo.csv',index=False);print('completed replication seed',seed,flush=True)
    pd.DataFrame(types).to_csv(out/'e9_attack_types.csv',index=False);df=pd.DataFrame(official);tests=[]
    for metric in ['acc','auc','novel','DR_matched_0.05','DR_matched_0.01']:
        ref=df[df.detector=='rbf'].set_index('seed')[metric].sort_index();block=[]
        for k in detectors:
            if k=='rbf':continue
            values=df[df.detector==k].set_index('seed')[metric].sort_index();diff=values-ref;p=1. if np.all(diff==0) else float(wilcoxon(diff,alternative='two-sided',method='auto').pvalue);block.append(dict(metric=metric,detector=k,reference='rbf',n=10,mean_difference=float(diff.mean()),p_raw=p))
        for r,p in zip(block,holm([r['p_raw'] for r in block])):r['p_holm']=float(p);tests.append(r)
    pd.DataFrame(tests).to_csv(out/'e9_statistics.csv',index=False)
