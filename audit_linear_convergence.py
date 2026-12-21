"""Retrospective solver audit, not a hyperparameter search change."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,warnings
from pathlib import Path
import numpy as np,pandas as pd
from joblib import Parallel,delayed
import nid_svm as N
import study as S
ROOT=Path(__file__).resolve().parent;os.environ['NID_DATA']=str(ROOT/'data/raw')

def one(pool,scope,rule,seed,fam):
    if rule=='ID':
        rng=np.random.default_rng(seed);sub=N.strat_sample(pool,5000,rng);h=N.strat_sample(pool,3000,rng,sub.index);n=None
    else:sub,h,n=S.lofo(pool,fam,seed)
    x,xx=S.prepare(sub,h,*([n] if n is not None else []))
    with warnings.catch_warnings(record=True):r=S.candidate_scores('linear',x,sub.y.values,xx[0],h.y.values,xx[1] if n is not None else None,seed)
    for row in r:row.update(scope=scope,rule=rule,seed=seed,inner_family=fam or 'ID')
    return r

def main():
    tr,_=N.load();tasks=[]
    for scope in ['all']+S.FAMS:
        pool=tr if scope=='all' else tr[tr.family!=scope]
        for rule in ['ID','FA']:
            for seed in S.SELECT_SEEDS:
                for fam in ([None] if rule=='ID' else [f for f in S.FAMS if f!=scope]):tasks.append((pool,scope,rule,seed,fam))
    rows=[r for rr in Parallel(n_jobs=2)(delayed(one)(*t) for t in tasks) for r in rr];df=pd.DataFrame(rows);o=ROOT/'results/full';df.to_csv(o/'e7_linear_convergence_audit.csv',index=False)
    original=pd.read_csv(o/'e7_candidates.csv');joined=df.merge(original[original.kernel=='linear'],on=['scope','rule','seed','inner_family','kernel','C','gamma_mult'],suffixes=('_audit','_original'));report={'rows':len(df),'capped_fits':int(df.iteration_cap_reached.sum()),'maximum_validation_score_difference':float(np.max(np.abs(joined.value_audit-joined.value_original))),'note':'The paper fixes max_iter=5000. Capped candidates are retained, not silently retuned; this audit identifies their scope. No replacement measurements are injected into selection.'};(o/'e7_convergence_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
