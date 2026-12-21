"""Download pinned public mirrors; verify hashes; never submit registration forms."""
import argparse, hashlib, json, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['nsl','unsw','cic','all'],default='nsl');a=ap.parse_args()
    records=json.loads((ROOT/'data/acquisition.json').read_text()); dest=ROOT/'data/raw';dest.mkdir(parents=True,exist_ok=True)
    if a.dataset in ['cic','all']:
        records += [{'name':'MachineLearningCSV.zip','url':'https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/c5637a4d7582337ef60cfb20b77227fbfe687ed6/csvs/MachineLearningCSV.zip?download=true'}]
    for r in records:
        name=r['name']; kind='nsl' if name.startswith('KDD') else ('unsw' if name.startswith('UNSW') else 'cic')
        if a.dataset not in [kind,'all']: continue
        p=dest/name; temp=p.with_suffix(p.suffix+'.part')
        if not p.exists():
            print('Downloading',name,flush=True)
            with urllib.request.urlopen(r['url'],timeout=120) as response, temp.open('wb') as out:
                while True:
                    block=response.read(1024*1024)
                    if not block: break
                    out.write(block)
            temp.replace(p)
        h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        if r.get('sha256') and h!=r['sha256']: raise ValueError('SHA256 mismatch: '+name)
        print(name,p.stat().st_size,h,flush=True)
        if kind=='cic': (ROOT/'data/cic_acquisition.json').write_text(json.dumps({**r,'sha256':h,'bytes':p.stat().st_size},indent=2))
if __name__=='__main__': main()
