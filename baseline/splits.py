"""CPU / NumPy. Run python splits.py [path/to/LocalLLM_Signal_Lab.html].
The optional HTML is used only for exact split-93 verification.
All score columns represent fractions (0 to 1)."""
from pathlib import Path
import csv,json,sys
import train as t
from train import np
home=Path(__file__).resolve().parent
file=Path(sys.argv[1]) if len(sys.argv)>1 else home.parent/'upload'/'LocalLLM_Signal_Lab.html'
reference=None
if file.is_file():
    reference=json.JSONDecoder().raw_decode(file.read_text(encoding='utf-8').split('const D=',1)[1])[0]
def split(s):
    rng=np.random.default_rng(s)
    t.te=np.sort(np.hstack([rng.choice(np.where(t.code==i)[0],2,replace=False) for i in range(8)]))
    t.tr=np.setdiff1d(np.arange(64),t.te)
    t.tr6=np.repeat(np.isin(np.arange(64),t.tr),6)
    assert len(t.tr)==48 and len(t.te)==16 and (np.bincount(t.code[t.te])==2).all()
def evaluate(seed,s):
    run=t.train(seed)[-1]; B=run['B']
    z=t.sender(run['A'])[1][-1]
    target=t.T.reshape(64,6)[t.te].astype(bool)
    def pred(signal):
        return t.recv(signal,B)[-1].reshape(64,6)[t.te]>=0
    base=pred(z)
    row=dict(split_seed=s,train_seed=seed,raw=(base==target).mean(),null=(pred(np.zeros_like(z))==target).mean(),
             shuffle=(base[:,None,:]==target[None,:,:]).mean())
    _,iw,ew=t.distill(z,B,8,'w')
    _,iff,ef=t.distill(z,B,8,'f')
    _,isend=t.local_ids(z,iff,8)
    for method,signal in [('w8',ew[iw]),('f8',ef[iff]),('s8',ef[isend])]:
        p=pred(signal)
        row[method]=(p==target).mean()
        row['match_'+method]=(p==base).mean()
        row['lost_'+method]=((p!=target)&(base==target)).mean()
        row['gained_'+method]=((p==target)&(base!=target)).mean()
        assert abs(row[method]-row['raw']-row['gained_'+method]+row['lost_'+method])<1e-10
    if s==93 and reference:
        orig=next(r['scores'] for r in reference['runs'] if r['seed']==seed)
        assert reference['test']==t.te.tolist()
        for metric in row.keys() & orig.keys():assert row[metric]==orig[metric],(seed,metric)
    return row
def write(name,rows):
    with (home/name).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)
if __name__=='__main__':
    records=[];parts=[];sets=[]
    for s in range(91,96):
        split(s)
        sets.append({'split_seed':s,'test_layouts':' '.join(map(str,t.te))})
        runs=[evaluate(seed,s) for seed in range(1,6)]
        records.extend(runs)
        means={m:float(np.mean([r[m] for r in runs])) for m in list(runs[0])[2:]}
        parts.append(dict(split_seed=s,**means))
        print(s,' '.join(f'{m}={100*v:.2f}' for m,v in means.items() if not m.startswith(('lost','gained'))),flush=True)
    write('runs.csv',records);write('splits.csv',parts);write('layouts.csv',sets)
    print('HTML verified:',bool(reference))
    for k in list(parts[0])[1:]:
        a=np.array([r[k]*100 for r in parts])
        print(k,'Mean %.3f, range %.3f to %.3f, sample SD %.3f'%(a.mean(),a.min(),a.max(),a.std(ddof=1)))
    for a,b in [('s8','raw'),('f8','raw'),('s8','w8'),('match_s8','match_w8'),('match_f8','match_s8')]:
        diff=np.array([(r[a]-r[b])*100 for r in parts])
        print(a,b, 'split means',diff.round(3),'all %.3f'%diff.mean())
