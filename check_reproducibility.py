"""Repeat E1 fits without reusing fitted estimators; report differences honestly."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,time
from pathlib import Path
import numpy as np
import nid_svm as N
ROOT=Path(__file__).resolve().parent;os.environ['NID_DATA']=str(ROOT/'data/raw')

def main():
    out=ROOT/'results/full';d=json.loads((out/'results_main.json').read_text());tr,te=N.load();rows=[]
    for seed in range(3):
        rng=np.random.default_rng(100+seed);sub=N.strat_sample(tr,8000,rng);val=N.strat_sample(tr,6000,rng,sub.index)
        for ki,k in enumerate(N.KERNELS):
            pre,m,_=N.fit_model(k,d['chosen_C'][k],sub);s,_=N.score(pre,m,te);z=np.load(out/'raw_scores'/f'score_{14+seed*8+ki*2:04d}.npz');old=z['score'];reference=next(r for r in d['runs'] if r['seed']==seed and r['kernel']==k);actual=N.metrics(te.y.values,s)
            rows.append(dict(seed=seed,kernel=k,max_abs_score_difference=float(np.max(np.abs(s-old))),identical_decisions=bool(np.array_equal(s>0,old>0)),metric_max_abs_difference=float(max(abs(actual[metric]-reference['official'][metric]) for metric in actual))))
    report={'check':'Independent full-size refits for all 12 E1 models; not a second full E1-E9 run','rows':rows,'all_decisions_identical':all(r['identical_decisions'] for r in rows),'max_metric_difference':max(r['metric_max_abs_difference'] for r in rows)}
    (out/'reproducibility_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
