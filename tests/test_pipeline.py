import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['NID_DATA']=str(ROOT/'data/raw')
import nid_svm as N

@pytest.fixture(scope='module')
def dataset():
    if not (ROOT/'data/raw/KDDTrain+.txt').exists(): pytest.skip('Download NSL-KDD for integration tests')
    return N.load()

def test_metrics_exact():
    m=N.metrics(np.array([0,0,1,1]),np.array([-2,1,2,-1])); assert m['acc']==.5;assert m['fpr']==.5;assert m['detection_rate']==.5;assert m['f1']==.5

def test_strict_threshold_ties():
    m=N.metrics(np.array([0,1]),np.array([0.,0.]));assert m['fpr']==0;assert m['detection_rate']==0

def test_family_map():
    assert N.FAMILY['normal']=='Normal';assert N.FAMILY['sqlattack']=='U2R';assert N.FAMILY['httptunnel']=='R2L'

def test_data_counts(dataset):
    tr,te=dataset;assert len(tr)==125973;assert len(te)==22544;assert sum(tr.family=='U2R')==52;assert sum(te.family=='U2R')==67
    assert sum(~te.label.isin(set(tr.label)))==3750

def test_no_label_or_difficulty_features(dataset):
    tr,_=dataset;pre=N.prep().fit(tr.head(100)); names=pre.get_feature_names_out();assert not any('label' in x or 'difficulty' in x or 'family' in x for x in names)

def test_disjoint_reproducible_sampling(dataset):
    tr,_=dataset;rng=np.random.default_rng(123);a=N.strat_sample(tr,500,rng);b=N.strat_sample(tr,500,rng,a.index);assert not set(a.index)&set(b.index)
    a2=N.strat_sample(tr,500,np.random.default_rng(123));assert a.index.tolist()==a2.index.tolist()

def test_preprocessing_not_changed_by_evaluation(dataset):
    tr,te=dataset;pre=N.prep().fit(tr.head(200));before=pre.named_transformers_['n'].mean_.copy();pre.transform(te.head(50));np.testing.assert_array_equal(before,pre.named_transformers_['n'].mean_)

def test_unknown_category_safe(dataset):
    tr,_=dataset;pre=N.prep().fit(tr.head(100));row=tr.head(1).copy();row['service']='never_seen_service';assert np.isfinite(pre.transform(row)).all()

def test_lofo_exclusion(dataset):
    tr,_=dataset;sub=N.strat_sample(tr[tr.family!='Probe'],500,np.random.default_rng(1));assert 'Probe' not in set(sub.family)

def test_unsw_schema():
    if not (ROOT/'data/raw/UNSW_NB15_training-set.csv').exists():pytest.skip('UNSW data not installed')
    from extend_unsw import load
    tr,te,features,cats,nums=load();assert len(features)==42;assert set(cats)=={'proto','service','state'};assert 'attack_cat' not in features;assert 'id' not in features

def test_measured_scores_replay():
    out=ROOT/'results/full' if (ROOT/'results/full/results_main.json').exists() else ROOT/'results/paper_verified';p=out/'results_main.json'
    if not p.exists():pytest.skip('Full results not yet available')
    import zipfile
    archive=out/'raw_scores.zip'
    if not (out/'raw_scores').exists() and archive.exists():
        with zipfile.ZipFile(archive) as z:z.extractall(out/'raw_scores')
    if not (out/'raw_scores/score_0014.npz').exists():pytest.skip('Raw scores unavailable')
    r=json.loads(p.read_text()); kernels=['linear','rbf','poly','sigmoid']
    for run in r['runs']:
        i=14+run['seed']*8+kernels.index(run['kernel'])*2;d=np.load(out/'raw_scores'/f'score_{i:04d}.npz');actual=N.metrics(d['y'],d['score'])
        for k,v in actual.items(): assert v==pytest.approx(run['official'][k],abs=1e-12)
