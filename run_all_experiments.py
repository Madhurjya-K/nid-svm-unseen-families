"""Auditable full NSL-KDD study. No supplied result is an input measurement."""
import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[_k]='1'
import argparse, contextlib, datetime, hashlib, importlib.metadata, json, platform, runpy, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
os.environ['NID_DATA']=str(ROOT/'data/raw')

def main():
    p=argparse.ArgumentParser();p.add_argument('--experiments',default='E1,E2,E3,E4,E5,E6,E7,E8,E9');p.add_argument('--output',default='results/full');a=p.parse_args()
    out=(ROOT/a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    exps=a.experiments.upper().split(',');os.environ['NID_OUTPUT']=str(out)
    meta={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'platform':platform.platform(),'python':sys.version,'cpu':platform.processor(),'threads':1,'dependencies':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scipy','scikit-learn','matplotlib']},'datasets':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'data/raw').glob('KDD*.txt')},'requested':exps}
    (out/('environment.json' if not (out/'environment.json').exists() else 'environment_resume.json')).write_text(json.dumps(meta,indent=2));status=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {};old=Path.cwd();os.chdir(out)
    try:
        if any(x in exps for x in ['E1','E2','E3','E4','E5']):
            import nid_svm as N
            raw=out/'raw_scores';raw.mkdir(exist_ok=True);N.RAW_DIR=raw
            t=time.perf_counter()
            with open(out/'e1_e5.log','w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                from types import SimpleNamespace
                N.main(SimpleNamespace(n_train=8000,seeds=3,lofo_n=5000,lofo_seeds=2))
            status['E1-E5']={'state':'completed','elapsed_s':time.perf_counter()-t}
            (out/'status.json').write_text(json.dumps(status,indent=2))
        if 'E6' in exps:
            t=time.perf_counter()
            with open(out/'e6.log','w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):runpy.run_path(str(ROOT/'sensitivity.py'),run_name='__sensitivity__')
            status['E6']={'state':'completed','elapsed_s':time.perf_counter()-t};(out/'status.json').write_text(json.dumps(status,indent=2))
        import study
        for e in ['E7','E8','E9']:
            if e in exps:
                if e=='E9' and (out/'e9_completed.json').exists():
                    status[e]=json.loads((out/'e9_completed.json').read_text());(out/'status.json').write_text(json.dumps(status,indent=2));continue
                t=time.perf_counter()
                with open(out/(e.lower()+'.log'),'w',encoding='utf8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):getattr(study,e.lower())(out)
                status[e]={'state':'completed','elapsed_s':time.perf_counter()-t};(out/'status.json').write_text(json.dumps(status,indent=2))
        import build_outputs
        build_outputs.build(out)
        status.pop('failure',None)
        (out/'status.json').write_text(json.dumps(status,indent=2))
        if all((out/f).exists() for f in ['e7_nested.csv','e8_recalibration.csv','e9_statistics.csv']):
            import validate_outputs
            validate_outputs.validate(out)
        if (out/'results_main.json').exists():
            import finalize_results
            finalize_results.finalize(out)
    except BaseException as err:
        status['failure']={'message':str(err),'traceback':traceback.format_exc()};raise
    finally:
        os.chdir(old);(out/'status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2))
if __name__=='__main__':main()
