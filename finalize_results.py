"""Independent measurements versus explicitly labelled manuscript references."""
import hashlib,json,sys,platform
from pathlib import Path
import numpy as np,pandas as pd
from build_outputs import table
ROOT=Path(__file__).resolve().parent

def finalize(out):
    out=Path(out);d=json.loads((out/'results_main.json').read_text());lines=['# Execution report','', 'This report distinguishes fresh measurements from manuscript reference values. All displayed run metrics below are computed from generated output files.','']
    reported={'linear':(.973,.749,.615,.075,.801),'rbf':(.992,.775,.629,.033,.891),'poly':(.992,.791,.659,.036,.855),'sigmoid':(.892,.762,.649,.089,.836)}
    rows=[]
    for k,g in pd.DataFrame(d['runs']).groupby('kernel'):
        h=np.mean([r['in_dist']['acc'] for r in g.to_dict('records')]); vals={m:np.mean([r['official'][m] for r in g.to_dict('records')]) for m in ['acc','detection_rate','fpr','auc']};r=dict(kernel=k,measured_holdout_acc=h,measured_official_acc=vals['acc'],measured_DR=vals['detection_rate'],measured_FPR=vals['fpr'],measured_AUC=vals['auc'],gap_points=100*(h-vals['acc']))
        for key,val in zip(['holdout_acc','official_acc','DR','FPR','AUC'],reported[k]):r['paper_'+key]=val;r['delta_'+key]=r['measured_'+key]-val
        rows.append(r)
        lines.append(f"- {k}: hold-out accuracy {h:.6f}; official accuracy {vals['acc']:.6f}; gap {100*(h-vals['acc']):.3f} points; DR {vals['detection_rate']:.6f}; FPR {vals['fpr']:.6f}; AUC {vals['auc']:.6f}.")
    table(pd.DataFrame(rows),out/'tables/paper_table7_comparison')
    n=d['nystroem_full_train'];lines+=['','## Full-data scalability reference','',f"125,973 records, 300 Nyström components: {json.dumps(n,sort_keys=True)}",'','## E1–E6 agreement and differences','', 'C-selection validation F1 values and selected C match the manuscript at its four-decimal reporting precision. Exact kernel aggregate metrics should be compared at the manuscript rounding precision, not inferred bit-identical from printed tables. The linear implementation has small row-level differences, including the second U2R fold; these are retained rather than edited to match a target value. Fresh timing values are machine-specific. The Nyström run is newly measured, not the originally reported run.']
    # Compare unchanged original supplied output separately; this is not a new measurement source.
    supplied=ROOT/'supplied_results/results_main.json'
    if supplied.exists():
        old=json.loads(supplied.read_text());diffs=[]
        for oldr,newr in zip(old.get('runs',[]),d['runs']):
            for metric,val in newr['official'].items():diffs.append(dict(seed=newr['seed'],kernel=newr['kernel'],metric=metric,supplied_value=oldr['official'][metric],measured_value=val,difference=val-oldr['official'][metric]))
        table(pd.DataFrame(diffs),out/'tables/supplied_vs_measured')
    p=out/'e7_nested.csv'
    if p.exists():
        df=pd.read_csv(p);z=df.groupby(['kernel','rule'])[['held_recall','normal_fpr']].mean()
        refs={('linear','ID'):.266,('linear','FA'):.262,('rbf','ID'):.088,('rbf','FA'):.324,('poly','ID'):.310,('poly','FA'):.320,('sigmoid','ID'):.266,('sigmoid','FA'):.120}
        cmp=[dict(kernel=k,rule=rule,paper_mean_held_recall=ref,measured_mean_held_recall=float(z.loc[(k,rule),'held_recall']),difference=float(z.loc[(k,rule),'held_recall'])-ref) for (k,rule),ref in refs.items()];table(pd.DataFrame(cmp),out/'tables/paper_table12_comparison')
        lines+=['','## Strict nested E7','',z.to_string(),'','These use disjoint newly specified selection/evaluation seeds because manuscript seeds are unavailable. The retuned ID baseline differs from the default E4/E9 baseline.']
    p=out/'e8_recalibration.csv'
    if p.exists():
        df=pd.read_csv(p);lines+=['','## E8 at m=500','',df[df.m==500].groupby(['setting','kernel','alpha'])[['fpr','detection_rate','novel']].mean().to_string(),'','All calibration indices are removed before evaluation. The spread across draws is retained in the raw CSV.']
    p=out/'e9_official.csv'
    if p.exists():
        df=pd.read_csv(p)
        refs={'linear':.749,'rbf':.778,'poly':.787,'sigmoid':.755,'logistic':.746,'random_forest':.772,'gradient_boosting':.788,'mlp':.785,'one_class':.781}
        measured=df.groupby('detector').acc.mean();table(pd.DataFrame([dict(detector=k,paper_official_acc=v,measured_official_acc=float(measured[k]),difference=float(measured[k])-v) for k,v in refs.items()]),out/'tables/paper_table15_comparison')
        lines+=['','## E9 ten-seed official test','',df.groupby('detector')[['holdout_acc','acc','detection_rate','fpr','auc','novel','DR_matched_0.05','DR_matched_0.01']].agg(['mean','std']).to_string(),'','Fresh seeds 3100–3109 are a replication, not an exact recovery of the manuscript. Paired Wilcoxon statistics and per-metric eight-comparison Holm correction are in e9_statistics.csv. Statistical significance is about training-subsample variability, not cross-network validity.']
    p=out/'e9_lofo.csv'
    if p.exists():lines+=['','## E9 held-out families','',pd.read_csv(p).groupby('detector')[['held_recall','normal_fpr','matched_recall','matched_fpr','auc']].mean().to_string()]
    cp=out/'e7_convergence_audit.json'
    if cp.exists():lines+=['','## Solver convergence audit','',cp.read_text(),'','The fixed manuscript iteration cap is retained. These capped candidate fits are a numerical limitation, not silently relabelled as converged solutions.']
    testlog=ROOT/'results/tests.log'
    if testlog.exists():lines+=['','## Unit and integration tests','',testlog.read_text(encoding='utf8').strip()]
    vp=out/'validation.json'
    if vp.exists():lines+=['','## Completeness and metric validation','', '```json',vp.read_text(),'```']
    rp=out/'reproducibility_checks.json'
    if rp.exists():
        reproduction=json.loads(rp.read_text());lines+=['','## Independent E1 refits','',f"All twelve full-size E1 models were independently refitted. Identical decisions: {reproduction['all_decisions_identical']}. Maximum absolute metric difference: {reproduction['max_metric_difference']:.12g}. This is not a claim that E7–E9 were each rerun twice."]
    status=json.loads((out/'status.json').read_text());lines+=['','## Recorded completion state','', '```json',json.dumps(status,indent=2),'```','','## Remaining limits','', '- The PDF does not identify the numeric E7–E9 seeds, and its E9 seed-100 figure conflicts with its new-seed claim. Fresh deterministic seeds are declared before selection.','- No exact equivalence is claimed between HistGradientBoosting and the LightGBM paper cited by the manuscript.','- E7 completely excludes the outer attack family from selection. Its final normals exclude final-model training, but are not globally reserved from all inner tuning; nested FPR is therefore not a fully selection-independent estimate.','- Finite-sample quantiles and ties do not guarantee exactly nominal FPR; matched-rate analysis records the attained value.','- Raw datasets and bulky regenerable decision-score caches are excluded from Git. Final CSV observations, environment records, figure sources and tables are committed.','- No real network deployment, drift validation or clinical/financial task is part of this project.','- No third-party redistribution rights or software license are invented.','','## Local reproduction','','See [reproduction guide](../../docs/reproduction_guide.md). Start from the repository root with `python run_all_experiments.py --output results/repeat`. Full protocols are CPU-heavy and do not run in CI.']
    text='\n'.join(lines)+'\n';(out/'COMPLETION_REPORT.md').write_text(text,encoding='utf8');(ROOT/'docs/results_and_discussion.md').write_text(text.replace('../../docs/reproduction_guide.md','reproduction_guide.md'),encoding='utf8')
    source={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py') if '.git' not in p.parts and '__pycache__' not in p.parts};(out/'source_checksums.json').write_text(json.dumps(source,indent=2));return text
if __name__=='__main__':print(finalize(ROOT/'results/full'))
