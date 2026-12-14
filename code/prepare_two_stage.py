from pathlib import Path
import argparse,hashlib,json,pickle
import pandas as pd
import numba_joint_kernel as K
import SPAC as S

def main():
    ap=argparse.ArgumentParser();
    ap.add_argument('--data',required=True);
    ap.add_argument('--root',required=True);
    ap.add_argument('--split',default=str(Path(__file__).parent/'fixed_split.json'))
    a=ap.parse_args();
    root=Path(a.root);
    (root/'work').mkdir(parents=True,exist_ok=True)
    split=json.loads(Path(a.split).read_text())
    data=Path(a.data);sha=hashlib.sha256(data.read_bytes()).hexdigest()
    
    if sha!=split['data_sha256']:
        raise ValueError('Different dataset: use an explicitly revised protocol')
    df = pd.read_parquet(data);
    trajs={};
    descs={}

    for (case,vid),g in df.groupby(['case','id']):
        key=f'{case}_{int(vid)}';
        t=K.prepare_trajectory(g.sort_values('t'))
        trajs[key]=t;
        descs[key]=S.spectral_descriptor(t)

    assert set(trajs)==set(split['train'])|set(split['val'])

    with (root/'work'/'prep.pkl').open('wb') as f:
        pickle.dump(dict(trajs=trajs,descs=descs,train=split['train'],val=split['val']),f,protocol=5)
    print('Prepared',len(trajs),'trajectories; training',len(split['train']),'validation',len(split['val']))

if __name__=='__main__':main()
