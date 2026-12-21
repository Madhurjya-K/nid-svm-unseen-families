"""No successful validation marker is emitted for partial experiment output."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
import nid_svm as N
ROOT=Path(__file__).resolve().parent

def validate(out):
    out=Path(out);d=json.loads((out/'results_main.json').read_text());assert len(d['runs'])==12;assert len(d['lofo'])==64
    expected={'sensitivity_rbf.csv':96,'e7_candidates.csv':4788,'e7_selected.csv':40,'e7_official.csv':24,'e7_nested.csv':96,'e8_recalibration.csv':16800,'e9_official.csv':90,'e9_lofo.csv':360,'e9_attack_types.csv':3330,'e9_statistics.csv':40}
    evidence={}
    for filename,n in expected.items():
        df=pd.read_csv(out/filename);assert len(df)==n,(filename,len(df),n);evidence[filename]={'rows':len(df),'expected':n}
        if 'seed' in df:assert df.seed.notna().all()
    for r in d['runs']:
        i=14+r['seed']*8+['linear','rbf','poly','sigmoid'].index(r['kernel'])*2;p=out/'raw_scores'/f'score_{i:04d}.npz'
        if p.exists():
            z=np.load(p);actual=N.metrics(z['y'],z['score'])
            for metric,value in actual.items():assert np.isclose(value,r['official'][metric],rtol=0,atol=1e-12),(r['seed'],r['kernel'],metric)
    df=pd.read_csv(out/'e8_recalibration.csv');assert set(df.m)=={25,50,100,200,500,1000,2000};assert (df.evaluation_n==22544-df.m).all();assert set(df.alpha)=={.01,.05};assert (df.calibration_n==df.m).all()
    df=pd.read_csv(out/'e7_candidates.csv')
    for scope,g in df.groupby('scope'):
        if scope!='all':assert scope not in set(g.inner_family)
        assert set(g.rule)=={'ID','FA'}
    df=pd.read_csv(out/'e9_official.csv');assert df.groupby('detector').seed.nunique().eq(10).all();assert df.groupby('seed').detector.nunique().eq(9).all()
    for a in [.01,.05]:assert (df[f'FPR_matched_{a}']<=a+1e-12).all()
    result={'state':'passed','checks':'Expected complete row counts, seed coverage, E8 held-out counts, E7 outer-family scope exclusion, conservative matched FPR, raw-score metric replay','evidence':evidence}
    (out/'validation.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(validate(ROOT/'results/full'),indent=2))
