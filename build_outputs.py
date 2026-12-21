"""Build figures and tables only from independently executed outputs."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix
import nid_svm as N
ROOT=Path(__file__).resolve().parent
import os
os.environ.setdefault('NID_DATA',str(ROOT/'data/raw'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'figure.constrained_layout.use':True})
COLORS=['#234D20','#8F3F26','#405D77','#8B6831','#67506F','#4D6A61','#8B4753','#525252','#9A752C']

def table(df,path):
    path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path.with_suffix('.csv'),index=False)
    def val(x):return f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    path.with_suffix('.md').write_text('| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)),encoding='utf8')

def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(path.with_suffix('.'+ext),bbox_inches='tight')
    plt.close(fig)

def bars(df,cols,title,path):
    fig,ax=plt.subplots(figsize=(9,4.8));df[cols].plot.bar(ax=ax,color=COLORS,width=.8);ax.set(title=title,ylabel='Rate',xlabel=df.index.name or 'Model');ax.set_ylim(0,1.05);ax.tick_params(axis='x',rotation=25);handles,labels=ax.get_legend_handles_labels();friendly={'holdout_acc':'Hold-out accuracy','acc':'Official-test accuracy','detection_rate':'Detection rate','fpr':'False-positive rate','f1':'F1','auc':'AUC','DR_matched_0.05':'Detection at matched 5% FPR'};ax.legend(handles,[friendly.get(x,x.replace('_',' ')) for x in labels],fontsize=8);save(fig,path)

def diagram(name,nodes,folder):
    folder.mkdir(parents=True,exist_ok=True);(folder/(name+'.mmd')).write_text('flowchart TD\n'+'\n'.join(f'  N{i}["{n.replace(chr(10),"<br/>")}"]'+(f' --> N{i+1}' if i<len(nodes)-1 else '') for i,n in enumerate(nodes)),encoding='utf8')
    fig,ax=plt.subplots(figsize=(11,max(4,len(nodes)*.82)));ax.axis('off');ax.set_title(name.replace('_',' ').title(),fontsize=16,pad=15)
    for i,n in enumerate(nodes):
        y=1-(i+.5)/len(nodes);ax.text(.5,y,n,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='square,pad=.5',fc='#EDF1E8',ec='#234D20'),fontsize=10)
        if i<len(nodes)-1:ax.annotate('',xy=(.5,y-.7/len(nodes)),xytext=(.5,y-.3/len(nodes)),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->',color='#234D20'))
    save(fig,folder/name)

def build(out):
    out=Path(out).resolve();tabs=out/'tables';figs=ROOT/'figures';tr,te=N.load();te['novel']=~te.label.isin(set(tr.label))&(te.y==1)
    comp=pd.concat([tr.family.value_counts().rename('train'),te.family.value_counts().rename('test')],axis=1).fillna(0).rename_axis('family').reset_index();table(comp,tabs/'dataset_composition');bars(comp.set_index('family')/comp[['train','test']].sum(),['train','test'],'Family proportions in official files',figs/'performance/attack_distribution')
    novel=te[te.y==1].groupby(['family','novel']).size().unstack(fill_value=0);novel.columns=['known','novel'];table(novel.reset_index(),tabs/'known_novel_composition');fig,ax=plt.subplots(figsize=(8,4));novel.plot.bar(stacked=True,ax=ax,color=COLORS);ax.set(title='Known and novel attack records in KDDTest+',ylabel='Records',xlabel='Family');save(fig,figs/'performance/known_novel_distribution')
    main=out/'results_main.json'
    if main.exists():
        d=json.loads(main.read_text());runs=[];families=[];transfer=[]
        for r in d['runs']:
            runs.append(dict(kernel=r['kernel'],seed=r['seed'],holdout_acc=r['in_dist']['acc'],**r['official'],fit_s=r['fit_s'],predict_s_per_1k=r['predict_s_per_1k']))
            families.append(dict(kernel=r['kernel'],seed=r['seed'],**r['family_recall'],known=r['known_attack_recall'],novel=r['novel_attack_recall']))
            for tag,v in r['threshold'].items():transfer.append(dict(kernel=r['kernel'],seed=r['seed'],target=tag,**v))
        rr=pd.DataFrame(runs);ff=pd.DataFrame(families);tt=pd.DataFrame(transfer)
        confusion=[]
        for seed in range(3):
            for ki,k in enumerate(['linear','rbf','poly','sigmoid']):
                fp=out/'raw_scores'/f'score_{14+seed*8+ki*2:04d}.npz'
                if not fp.exists():continue
                scores=np.load(fp)['score']
                for fam in ['DoS','Probe','R2L','U2R']:
                    mask=(te.family==fam)|(te.y==0);tn,fpn,fn,tp=confusion_matrix(te.y.values[mask],scores[mask]>0,labels=[0,1]).ravel();confusion.append(dict(seed=seed,kernel=k,family=fam,tn=int(tn),fp=int(fpn),fn=int(fn),tp=int(tp)))
        if confusion:table(pd.DataFrame(confusion),tabs/'e2_confusion_counts')
        for name,df in [('overall_classification',rr),('family_detection',ff),('threshold_transfer',tt),('lofo',pd.DataFrame(d['lofo']))]:table(df,tabs/name)
        table(pd.DataFrame(d['C_sweep_val_f1']).rename_axis('C').reset_index(),tabs/'validation_selection');table(pd.DataFrame([dict(kernel=k,C=v) for k,v in d['chosen_C'].items()]),tabs/'kernel_configuration')
        bars(rr.groupby('kernel').mean(numeric_only=True),['holdout_acc','acc'],'Random hold-out versus official test',figs/'performance/protocol_gap');bars(rr.groupby('kernel').mean(numeric_only=True),['detection_rate','fpr','f1','auc'],'Kernel performance on KDDTest+',figs/'performance/kernel_comparison');bars(ff.groupby('kernel').mean(numeric_only=True),['DoS','Probe','R2L','U2R'],'Recall by attack family',figs/'performance/per_family_recall');bars(ff.groupby('kernel').mean(numeric_only=True),['known','novel'],'Known versus novel attack recall',figs/'performance/known_novel_recall')
        fig,ax=plt.subplots(figsize=(8,5))
        for k,g in tt.groupby('kernel'):
            avg=g.groupby('target')[['fpr','detection_rate']].mean();ax.plot(avg.fpr,avg.detection_rate,'o-',label=k)
        for a in [.01,.05]:ax.axvline(a,color='grey',ls='--',lw=.7)
        ax.set(title='Transferred thresholds miss their target rates',xlabel='Realised test FPR',ylabel='Detection rate');ax.legend();save(fig,figs/'performance/threshold_transfer')
        lo=pd.DataFrame(d['lofo']).groupby(['family','kernel']).mean(numeric_only=True).reset_index();table(lo,tabs/'lofo_summary')
        fig,axs=plt.subplots(1,4,figsize=(14,4),sharey=True)
        for ax,(fam,g) in zip(axs,lo.groupby('family')):
            x=np.arange(len(g));ax.bar(x-.18,g.unseen_recall,.36,label='Held out',color=COLORS[0]);ax.bar(x+.18,g.control_seen_recall,.36,label='Seen control',color=COLORS[1]);ax.set(title=fam,xticks=x,xticklabels=g.kernel,ylim=(0,1));ax.tick_params(axis='x',rotation=50)
        axs[0].set_ylabel('Family recall');axs[-1].legend(fontsize=8);fig.suptitle('Cost of withholding an attack family');save(fig,figs/'comparisons/lofo_seen_control')
        nys=d['nystroem_full_train'];cost=rr.groupby('kernel')[['fit_s','acc','detection_rate','fpr']].mean().reset_index();cost.loc[len(cost)]=['Nystroem',nys['fit_s'],nys['official']['acc'],nys['official']['detection_rate'],nys['official']['fpr']];table(cost,tabs/'scalability');fig,ax=plt.subplots(figsize=(8,4));ax.bar(cost.kernel,cost.fit_s,color=COLORS);ax.set(title='Measured fitting cost (Nyström includes preprocessing)',ylabel='Seconds',xlabel='Model / training budget');save(fig,figs/'comparisons/scalability')
    for path in out.glob('*.csv'):
        df=pd.read_csv(path);table(df,tabs/path.stem)
        numeric=[c for c in df.select_dtypes(include='number') if c not in ['seed','draw']];groups=[c for c in ['scope','rule','setting','kernel','detector','family','m','alpha','C','gamma_mult','target'] if c in df.columns]
        if groups and numeric:
            keep=[c for c in numeric if c not in groups]
            if keep:table(df.groupby(groups)[keep].agg(['mean','std']).reset_index().pipe(lambda x:x.set_axis(['_'.join(str(y) for y in c if y!='') if isinstance(c,tuple) else c for c in x.columns],axis=1)),tabs/(path.stem+'_summary'))
    sens=out/'sensitivity_rbf.csv'
    if sens.exists():
        s=pd.read_csv(sens);fig,axs=plt.subplots(1,4,figsize=(14,4))
        for ax,(fam,g) in zip(axs,s.groupby('family')):
            z=g.pivot_table(index='C',columns='gamma_mult',values='unseen_recall');im=ax.imshow(z,vmin=0,vmax=1,cmap='Greens');ax.set(title=fam,xticks=range(len(z.columns)),xticklabels=z.columns,yticks=range(len(z.index)),yticklabels=z.index,xlabel='gamma / gamma_scale',ylabel='C')
            for i in range(len(z.index)):
                for j in range(len(z.columns)):ax.text(j,i,f'{z.iloc[i,j]:.2f}',ha='center',va='center',color='white' if z.iloc[i,j]>.55 else 'black',fontsize=8)
        fig.suptitle('E6 held-out recall across bandwidths');save(fig,figs/'sensitivity/rbf_bandwidth')
    p=out/'e7_nested.csv'
    if p.exists():
        df=pd.read_csv(p);z=df.pivot_table(index='kernel',columns='rule',values='held_recall');bars(z,list(z.columns),'Strict nested family-aware tuning',figs/'comparisons/family_aware_nested')
    p=out/'e8_recalibration.csv'
    if p.exists():
        df=pd.read_csv(p);fig,axs=plt.subplots(1,2,figsize=(12,4.5))
        for setting,g0 in df.groupby('setting'):
            for alpha,g in g0.groupby('alpha'):
                z=g.groupby('m').fpr.agg(['mean',lambda x:x.quantile(.05),lambda x:x.quantile(.95)]);axs[0].plot(z.index,z['mean'],marker='o',label=f'{setting}, target {alpha:.0%}');axs[0].fill_between(z.index,z.iloc[:,1],z.iloc[:,2],alpha=.10)
                zz=g.groupby('m').detection_rate.mean();axs[1].plot(zz.index,zz.values,marker='o',label=f'{setting}, {alpha:.0%}')
        for ax in axs:ax.set_xscale('log');ax.set_xlabel('Calibration normals m');ax.legend(fontsize=8)
        axs[0].set(title='E8 realised FPR: mean and 5–95% range',ylabel='FPR');axs[1].set(title='E8 detection rate',ylabel='Detection rate');save(fig,figs/'performance/recalibration')
    p=out/'e9_official.csv'
    if p.exists():
        df=pd.read_csv(p);bars(df.groupby('detector').mean(numeric_only=True),['acc','auc','DR_matched_0.05'],'Nine-detector comparison',figs/'comparisons/baseline_detectors');fig,ax=plt.subplots(figsize=(11,5));models=list(df.detector.unique());ax.boxplot([df[df.detector==k].acc for k in models],tick_labels=models);ax.tick_params(axis='x',rotation=30);ax.set(title='Ten fresh seeds: official-test accuracy',ylabel='Accuracy');save(fig,figs/'statistical_analysis/ten_seed_distributions')
        fig,axs=plt.subplots(1,2,figsize=(13,5));grid=np.linspace(0,1,1001)
        for k in models:
            rocs=[];prs=[]
            for fp in sorted((out/'e9_scores').glob(k+'_*.npz')):
                z=np.load(fp);fpr,tpr,_=roc_curve(z['y'],z['score']);rocs.append(np.interp(grid,fpr,tpr));prec,rec,_=precision_recall_curve(z['y'],z['score']);prs.append(np.interp(grid,rec[::-1],prec[::-1]))
            if rocs:axs[0].plot(grid,np.mean(rocs,axis=0),label=k);axs[1].plot(grid,np.mean(prs,axis=0),label=k)
        axs[0].set(title='Mean ROC over ten fresh seeds',xlabel='FPR',ylabel='Detection rate',xlim=(0,.3));axs[1].set(title='Mean precision–recall curve',xlabel='Recall',ylabel='Precision');axs[1].legend(fontsize=7);save(fig,figs/'comparisons/roc_precision_recall')
        # One real representative seed, all test normals versus each family (no synthetic counts).
        fig,axs=plt.subplots(2,2,figsize=(9,8));z=np.load(out/'e9_scores/rbf_3100.npz');s=z['score']
        for ax,fam in zip(axs.ravel(),['DoS','Probe','R2L','U2R']):
            mask=(te.family==fam)|(te.y==0);cm=confusion_matrix(te.y.values[mask],s[mask]>0);ax.imshow(cm,cmap='Greens');ax.set(title=f'RBF: Normal vs {fam}',xlabel='Predicted',ylabel='True',xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Attack'],yticklabels=['Normal','Attack'])
            for i in range(2):
                for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.suptitle('Per-family confusion matrices, fresh seed 3100');save(fig,figs/'performance/confusion_matrices')
    score_example=out/'e9_scores/rbf_3100.npz'
    if score_example.exists():
        z=np.load(score_example);s=z['score'];sv=z['holdout_score'];fig,axs=plt.subplots(2,1,figsize=(9,7));bins=np.arange(-3,3.21,.2)
        for values,label in [(sv[z['holdout_y']==0],'Normal, source hold-out'),(s[te.y.values==0],'Normal, official test')]:axs[0].hist(np.clip(values,-3,3),bins=bins,weights=np.ones(len(values))/len(values),histtype='step',label=label)
        for mask,label in [(((te.y==1)&~te.novel).values,'Known-type attack'),(te.novel.values,'Novel-type attack')]:
            values=s[mask];axs[1].hist(np.clip(values,-3,3),bins=bins,weights=np.ones(len(values))/len(values),histtype='step',label=label)
        threshold=np.quantile(sv[z['holdout_y']==0],.95)
        for ax in axs:ax.axvline(0,color='grey',ls='--',label='Default threshold');ax.axvline(threshold,color=COLORS[1],ls=':',label='Source 5% threshold');ax.set_ylabel('Fraction of records per bin');ax.legend(fontsize=8)
        axs[0].set_title('Shifted normal-score tail, fresh RBF seed 3100');axs[1].set_xlabel('RBF decision value (tails clipped)');save(fig,figs/'performance/score_shift_mechanism')
    p=out/'e9_statistics.csv'
    if p.exists():
        df=pd.read_csv(p);z=df.pivot(index='detector',columns='metric',values='p_holm');fig,ax=plt.subplots(figsize=(9,6));ax.imshow(-np.log10(z.clip(lower=1e-8)),cmap='Greens');ax.set(xticks=range(len(z.columns)),yticks=range(len(z.index)),xticklabels=z.columns,yticklabels=z.index,title='Paired Wilcoxon: Holm-adjusted p-values');ax.tick_params(axis='x',rotation=25)
        for i in range(len(z.index)):
            for j in range(len(z.columns)):ax.text(j,i,f'{z.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8)
        save(fig,figs/'statistical_analysis/holm_significance')
    p=out/'e9_attack_types.csv'
    if p.exists():
        df=pd.read_csv(p);z=df.pivot_table(index='detector',columns='label',values='recall');fig,ax=plt.subplots(figsize=(19,6));im=ax.imshow(z,vmin=0,vmax=1,cmap='Greens',aspect='auto');ax.set(xticks=range(len(z.columns)),yticks=range(len(z.index)),xticklabels=z.columns,yticklabels=z.index,title='Recall on every official-test attack type');ax.tick_params(axis='x',rotation=90);fig.colorbar(im,ax=ax,label='Recall');save(fig,figs/'performance/attack_type_recall')
    diagrams={
    'overall_research_workflow':['Read official KDDTrain+ and KDDTest+','Validate features, attack mapping, and source checksums','Train-only preprocessing on each sampled subset','E1–E6: protocol, error, threshold, LOFO, cost, sensitivity','E7–E8: nested selection and disjoint recalibration','E9: fresh-seed replication, nine detectors, paired statistics','Publish measured tables, curves, configurations, and limitations'],
    'system_architecture':['Raw public files + SHA-256 metadata','Validated pandas records: 41 features + binary label + family','Seed-controlled sampling and split assertions','Training-only ColumnTransformer → model factories','Experiment runners → raw decision values + metrics + logs','Result builder → CSV / Markdown tables + PNG / PDF / SVG'],
    'dataset_processing_pipeline':['43 raw columns: 41 features + label + difficulty','Exclude difficulty, label, family, y from model inputs','Map 39 attack types to four analysis families','Categorical: protocol / service / flag → one-hot, unknown = zero','Numeric: 38 features → training-subset z-score','Concatenate numeric and categorical features'],
    'leakage_free_preprocessing':['Choose training indices before fitting transformations','Fit encoder categories only on training subset','Fit numeric mean and standard deviation only on training subset','Transform validation, held-out family, normals, or official test','Never refit on an evaluation partition'],
    'svm_model_architecture':['Encoded and standardised input x','Linear primal squared-hinge OR kernel support-vector expansion','Decision value f(x), attack scores oriented upward','Strict decision: attack iff f(x) > threshold','Evaluate ranking separately from threshold-dependent metrics'],
    'four_kernel_comparison':['Same training and evaluation records across kernels','Linear: dot product, primal LinearSVC','RBF: exp(−gamma × squared distance)','Polynomial: (gamma × dot product + 1)^3','Sigmoid: tanh(gamma × dot product), may be indefinite','Compare protocol gap, family recall, FPR and AUC'],
    'experimental_framework':['Freeze data, sampling budgets, seeds, and candidate grids','Measure with E1–E6 without official-test selection','Evaluate proposed remedies using strict E7 and disjoint E8','Replicate with E9 paired subsets and fresh seeds','Keep manuscript references separate from new measurements'],
    'e1_e9_overview':['E1 protocol gap | E2 family and novelty errors | E3 threshold transfer','E4 LOFO with seen-family controls | E5 full-data Nyström','E6 RBF C × bandwidth sensitivity','E7 ID versus family-aware: official test A and strict nested test B','E8 normal-only on-site threshold recalibration','E9 ten-seed, nine-detector replication with Wilcoxon–Holm'],
    'lofo_workflow':['Choose outer held-out attack family F','Train on 5,000 records excluding every record of F','Fit preprocessing only on this training subset','Evaluate up to 3,000 F records and 3,000 disjoint normals','Separately train all-family seen control on 5,000 records','Evaluate control on disjoint family records; retain both recalls'],
    'nested_family_aware_tuning':['Remove outer family completely from available pool','Within reduced pool, ID scores disjoint validation F1','FA rotates over remaining three inner families','Fit preprocessing afresh for every inner training subset','Mean inner balanced accuracy selects C and bandwidth','Train selected setting outside outer family','Evaluate outer-family recall and FPR on unseen normals'],
    'threshold_calibration_recalibration':['Fit classifier only on labelled training records','E3: quantile on hold-out normal scores → transfer unchanged','E8: sample m target normals → set quantile threshold','Remove every calibration record from target evaluation','Evaluate remaining target normals and all target attacks','Repeat 50 independently seeded draws; report distribution','Matched-FPR test-label thresholds are analysis only, not deployment']}
    diagrams['deployment_procedure']=['Select settings using nested family-aware evidence where it helps','Train with training-only preprocessing','Collect clean representative target normals','Recalibrate threshold from normal score quantile (tested in E8)','Verify FPR on a second disjoint sample (deployment recommendation)','Monitor confirmed-normal traffic and repeat if needed (not evaluated)']
    for name,nodes in diagrams.items():diagram(name,nodes,ROOT/'diagrams'/name)
    inventory=[{'path':str(p.relative_to(ROOT)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for base in [out,figs,ROOT/'diagrams'] for p in base.rglob('*') if p.is_file() and p.name!='inventory.json']
    (out/'inventory.json').write_text(json.dumps(inventory,indent=2));print(f'Built {len(inventory)} evidence artifacts',flush=True)
if __name__=='__main__':build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/full')
