import os,sys
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['NID_DATA']=str(ROOT/'data/raw')
import study as S
import nid_svm as N

def test_candidate_count():
    assert sum(len(S.grid(k)) for k in S.KS)==76

def test_fresh_seed_sets():
    original=set([0,100,101,102,500,501,900,901]);assert not original&set(S.SELECT_SEEDS+S.EVAL_SEEDS+S.REPLICATION_SEEDS)
    assert len(set(S.REPLICATION_SEEDS))==10

def test_holm_known_case():
    np.testing.assert_allclose(S.holm([.01,.04,.03]),[.03,.06,.06])

def test_matched_threshold_conservative_ties():
    for x in [np.arange(9711),np.repeat(np.arange(10),300),np.ones(3000)]:
        for a in [.01,.05]:assert np.mean(x>S.matched_threshold(x,a))<=a

def test_all_model_factories():
    for k in S.KS+['logistic','random_forest','gradient_boosting','mlp','one_class']:assert S.model(k) is not None

def test_target_recalibration_disjoint():
    y=np.r_[np.zeros(9711),np.ones(12833)];idx=np.where(y==0)[0]
    for m in [25,50,100,200,500,1000,2000]:
        cal=np.random.default_rng(np.random.SeedSequence([4100,100,m,0])).choice(idx,m,replace=False);mask=np.ones(len(y),bool);mask[cal]=False
        assert not set(cal)&set(np.where(mask)[0]);assert y[cal].sum()==0;assert y[mask].sum()==12833

def test_outer_family_never_reaches_inner_preprocessing():
    # Structural audit, without loading or fitting the large benchmark.
    import inspect
    source=inspect.getsource(S.e7);assert "tr[tr.family!=scope]" in source
    assert "scope not in set(sub.family)" in inspect.getsource(S.selection_task)

@pytest.mark.skipif(not (ROOT/'data/raw/KDDTrain+.txt').exists(),reason='benchmark not installed')
def test_actual_outer_inner_exclusion():
    tr,_=N.load()
    for outer in S.FAMS:
        pool=tr[tr.family!=outer]
        for inner in [f for f in S.FAMS if f!=outer]:
            sub,h,n=S.lofo(pool,inner,2100)
            assert outer not in set(sub.family)|set(h.family)|set(n.family)
            assert inner not in set(sub.family)
            assert not set(sub.index)&(set(h.index)|set(n.index))
            assert len(sub)==5000

@pytest.mark.skipif(not (ROOT/'data/raw/KDDTrain+.txt').exists(),reason='benchmark not installed')
def test_unknown_category_block_zero():
    tr,_=N.load();a=tr.head(100);pre=N.prep().fit(a);row=a.head(1).copy();row.loc[:,'protocol_type']='UNSEEN';row.loc[:,'service']='UNSEEN';row.loc[:,'flag']='UNSEEN';x=pre.transform(row);cat_n=sum(len(c) for c in pre.named_transformers_['c'].categories_);assert np.all(x[0,:cat_n]==0)

def test_metrics_against_sklearn():
    from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
    y=np.array([0,0,1,1,1]);s=np.array([-.5,.1,.2,-.3,.9]);m=N.metrics(y,s);assert m['acc']==accuracy_score(y,s>0);assert m['precision']==precision_score(y,s>0);assert m['detection_rate']==recall_score(y,s>0);assert m['f1']==pytest.approx(f1_score(y,s>0));assert m['auc']==roc_auc_score(y,s)
