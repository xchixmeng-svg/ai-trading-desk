import numpy as np, pandas as pd, pickle, os
H=3600_000; H4=4*H; D=24*H
B=pickle.load(open('/home/claude/work/k1h.pkl','rb'))
FU=pickle.load(open('/home/claude/work/fund.pkl','rb'))
T_START=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
T_END=int(pd.Timestamp('2026-12-01',tz='UTC').value//10**6)
G=np.arange(T_START,T_END,H)          # hourly grid by open_time
N=len(G)
SY=sorted(B)
def dense(s):
    a=B[s]; i=((a[:,0]-T_START)//H).astype(int); ok=(i>=0)&(i<N)
    out=np.full((N,5),np.nan); out[i[ok]]=a[ok,1:6]; return out
if not os.path.exists('/home/claude/work/dense.npy'):
    X=np.stack([dense(s) for s in SY],1).astype(np.float32)   # N x S x 5 (o,h,l,c,qv)
    np.save('/home/claude/work/dense.npy',X)
X=np.load('/home/claude/work/dense.npy',mmap_mode='r')
def rank4():
    p='/home/claude/work/rank4.pkl'
    if os.path.exists(p): return pickle.load(open(p,'rb'))
    q=np.nan_to_num(np.asarray(X[:,:,4],dtype=np.float64))
    first=np.array([B[s][0,0] for s in SY])
    cs=np.vstack([np.zeros((1,len(SY))),np.cumsum(q,0)])
    R={}
    for t0 in range(int(G[0]-G[0]%H4+H4),int(G[-1])+H,H4):
        i=(t0-T_START)//H
        if i-720<0: continue
        v=cs[i]-cs[i-720]; v=np.where((first<=t0-720*H)&(v>0),v,-1)
        top=np.argsort(-v)[:100]; R[t0]={SY[j]:r for r,j in enumerate(top) if v[j]>0}
    pickle.dump(R,open(p,'wb')); return R
def rank_at(R,t_known):
    t0=t_known-t_known%H4; return R.get(t0,{})
def fund(s,a,b,side):
    if s not in FU: return 0.0
    ts,r=FU[s]; return side*float(r[np.searchsorted(ts,a,side='right'):np.searchsorted(ts,b,side='right')].sum())
