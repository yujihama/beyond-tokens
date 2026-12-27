"""Non-verbal communication on a fully enumerable synthetic task. CPU, NumPy only."""
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
import itertools, json
import numpy as np
# Three districts; two passable/blocked routes per district. Sender sees statuses alone.
X=np.array(list(itertools.product([-1.,1.],repeat=6)))
Y=(X[:,::2]!=X[:,1::2]).astype(float)
# The receiver alone sees a district and which of two complementary questions to answer.
goal=np.vstack([np.r_[a,j] for a in (1.,-1.) for j in np.eye(3)])

T=np.c_[Y,1-Y].reshape(-1,1)
code=Y.astype(int)@np.array([4,2,1])
rng=np.random.default_rng(93)
te=np.sort(np.hstack([rng.choice(np.where(code==i)[0],2,replace=False) for i in range(8)]))
tr=np.setdiff1d(np.arange(64),te)
tr6=np.repeat(np.isin(np.arange(64),tr),6)
def logistic(z):
    return 1/(1+np.exp(-np.clip(z,-70,70)))
def forward(x,W,linear=False):
    h=[x]
    for i in range(0,len(W),2):
        u=h[-1]@W[i]+W[i+1]
        h.append(u if linear and i==len(W)-2 else np.tanh(u))
    return h
def backward(d,h,W,linear=False):
    grads=[]
    for j in reversed(range(len(h)-1)):
        if not(linear and j==len(h)-2):
            d=d*(1-h[j+1]**2)
        grads[0:0]=[h[j].T@d,d.sum(0)]
        d=d@W[2*j].T
    return grads,d
def init(rng,widths):
    w=[]
    for a,b in zip(widths,widths[1:]):
        w+=[rng.normal(0,np.sqrt(2/(a+b)),(a,b)),np.zeros(b)]
    return w
class Adam:
    def __init__(self,w,lr):
        self.w=w;self.lr=lr;self.m=[np.zeros_like(a) for a in w];self.v=[np.zeros_like(a) for a in w]
    def step(self,grad,t):
        for i,g in enumerate(grad):
            self.m[i]=.9*self.m[i]+.1*g
            self.v[i]=.999*self.v[i]+.001*g*g
            self.w[i]-=self.lr/(1-.9**t)*self.m[i]/(np.sqrt(self.v[i]/(1-.999**t))+1e-8)
def sender(A):
    h=forward(X.reshape(-1,2),A[:2])
    # Share route-pair encoder across districts. A receives no district or goal query.
    a=forward(h[-1].reshape(64,-1),A[2:])
    return h,a
def recv(z,B):
    return forward(np.c_[np.repeat(z,6,axis=0),np.tile(goal,(len(z),1))],B,True)
def train(seed):
    r=np.random.default_rng(seed)
    A=init(r,[2,6])+init(r,[18,16,6])
    B=init(r,[10,24,16,1])
    opt=Adam(A+B,.019)
    snaps=[]
    for t in range(601):
        h,a=sender(A)
        z=a[-1]
        b=recv(z,B); pred=logistic(b[-1])
        if t in (0,10,20,40,80,160,300,600):
            snaps.append(dict(t=t,A=[u.copy() for u in A],B=[u.copy() for u in B],
                     train=float(((pred[tr6]>=.5)==T[tr6]).mean())))
        if t==600:break
        d=(pred-T)*tr6[:,None]/tr6.sum()
        gb,f=backward(d,b,B,True)
        dz=f[:,:6].reshape(64,6,6).sum(1)
        ga,denc=backward(dz,a,A[2:])
        ge,_=backward(denc.reshape(192,6),h,A[:2])
        opt.step(ge+ga+gb,t+1)
    return snaps
def nearest(z,c):
    return np.argmin(((z[:,None]-c[None])**2).sum(2),1)
def cluster(z,k):
    # k-means with 40 deterministic restarts; no labels used.
    r=np.random.default_rng(142)
    best=np.inf
    for _ in range(40):
        c=z[r.choice(tr,k,replace=False)]
        for it in range(50):
            idx=nearest(z[tr],c)
            if len(set(idx))<k:break
            c1=np.stack([z[tr][idx==j].mean(0) for j in range(k)])
            stop=np.max(np.abs(c1-c))<1e-10;c=c1
            if stop:break
        if len(set(idx))<k: continue
        cost=((c[idx]-z[tr])**2).sum()
        if cost<best:best=cost;out=c.copy()
    return out,nearest(z,out)
def distill(z,B,k,mode):
    feat=z if mode=='w' else logistic(recv(z,B)[-1].reshape(64,6))
    centers,idx=cluster(feat,k)
    # Freeze the receiver. Distill the six teacher logits into one embedding per new ID.
    teacher=recv(z,B)[-1].reshape(64,6)
    E=np.zeros((k,6)); opt=Adam([E],.045)
    for t in range(1,351):
        b=recv(E[idx],B)
        d=(b[-1]-teacher.reshape(-1,1))*tr6[:,None]/tr6.sum()
        _,f=backward(d,b,B,True)
        grad=np.zeros_like(E)
        np.add.at(grad,idx,f[:,:6].reshape(64,6,6).sum(1))
        opt.step([grad],t)
    return centers,idx,E
def local_ids(z,idx,k):
    # Sender-only classifier trained on cluster IDs of the 48 training layouts.
    net=init(np.random.default_rng(2026),[6,24,k])
    opt=Adam(net,.025)
    y=np.eye(k)[idx[tr]]
    for t in range(1,401):
        h=forward(z[tr],net,True)
        u=h[-1]
        p=np.exp(u-u.max(axis=1,keepdims=True))
        p/=p.sum(axis=1,keepdims=True)
        grad,_=backward((p-y)/len(tr),h,net,True)
        opt.step(grad,t)
    return net,np.argmax(forward(z,net,True)[-1],axis=1)
def evalrun(seed):
    snaps=train(seed); model=snaps[-1];A=model['A'];B=model['B']
    z=sender(A)[1][-1]
    def test(z1):
        p=recv(z1,B)[-1].reshape(64,6)
        return ((p[te]>=0)==T.reshape(64,6)[te]).mean()
    scores={'raw':test(z),'null':test(np.zeros_like(z))}
    # Average exactly over all randomly reassigned held-out senders, including self.
    preds=recv(z,B)[-1].reshape(64,6)[te]>=0
    scores['shuffle']=(preds[:,None,:]==T.reshape(64,6)[te][None,:,:]).mean()
    words={}
    for mode in ('w','f'):
        for k in (2,4,8):
            cent,idx,E=distill(z,B,k,mode)
            key=mode+str(k)
            scores[key]=test(E[idx])
            words[key]={'centers':cent,'index':idx,'E':E}
            p=(recv(E[idx],B)[-1].reshape(64,6)[te]>=0)
            scores['match_'+key]=(preds==p).mean()
            if mode=='f':
                enc,local=local_ids(z,idx,k)
                new='s'+str(k)
                words[new]={'index':local,'E':E,'encoder':enc}
                scores[new]=test(E[local])
                p2=(recv(E[local],B)[-1].reshape(64,6)[te]>=0)
                scores['match_'+new]=(preds==p2).mean()
    mu=z[tr].mean(0)
    _,s,vt=np.linalg.svd(z[tr]-mu,full_matrices=False)
    return dict(seed=seed,snaps=snaps,words=words,scores=scores,mu=mu,pcs=vt[:3],ev=(s*s/(s@s))[:3])
def serialize(t):
    if isinstance(t,np.ndarray):return t.tolist()
    return t.item()
if __name__=='__main__':
    runs=[]
    for seed in [1,2,3,4,5]:
        run=evalrun(seed);runs.append(run)
        print(seed,{k:round(v*100,2) for k,v in run['scores'].items()},'PCA',run['ev'].round(3),
              'train', [round(q['train'],3) for q in run['snaps']],flush=True)
    result=dict(X=X,train=tr,test=te,runs=runs)
    Path(__file__).with_name('runs.json').write_text(json.dumps(result,default=serialize,separators=(',',':')))
