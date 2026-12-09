import numpy as np, pandas as pd, pickle
from core import X,N,SY,G,H,T_START,B,rank4
class _F(dict):
    def __missing__(self,tf):
        d={k:np.load(f'/home/claude/work/Fn/{tf}_{k}.npy',mmap_mode='r') for k in ['o','h','l','c','q','e20','e50','e200','macd','hist','rsi','atr']}
        self[tf]=d; return d
F=_F()
M=np.load('/home/claude/work/metr.npz',mmap_mode='r')
LS,TT,OI,TK=M['LS'],M['TT'],M['OI'],M['TK']
S=len(SY); ii=np.arange(N); K4=(ii+1)//4-1; KD=(ii+1)//24-1
h=F['h']; O,Hh,L,C,Q=h['o'],h['h'],h['l'],h['c'],h['q']
def asof(tf,key,k): a=F[tf][key]; return a[np.clip(k,0,len(a)-1)]
FIRST=np.array([(B[s][0,0]-T_START)//H for s in SY])
AGE=ii[:,None]-FIRST[None,:]
R4=rank4()
def rolling(a,n,fn):
    return getattr(pd.DataFrame(a).rolling(n,min_periods=n),fn)().to_numpy(np.float32)
def shift(a,n):
    out=np.full_like(a,np.nan); out[n:]=a[:-n]; return out
ev=[]
def add(name,mask,side,stop,gap=24):
    I,J=np.nonzero(mask)
    st=stop[I,J]
    last={}
    o=np.lexsort((I,J))
    keep=[]
    for t in o:
        i,j=I[t],J[t]
        if last.get(j,-10**9)+gap>i: continue
        last[j]=i; keep.append(t)
    keep=np.array(keep,int)
    df=pd.DataFrame({'fam':name,'i':I[keep],'j':J[keep],'side':side,'stop':st[keep]})
    ev.append(df); print(name,len(df),flush=True)
c=C
lo6=rolling(L,6,'min'); hi6=rolling(Hh,6,'max'); lo72=rolling(L,72,'min')
# F7
age=AGE; v24=rolling(Q,24,'sum'); lo72p=shift(lo72,1); hi72=rolling(Hh,72,'max')
m=(age>=72)&(age<=720)&(c<lo72p)&(v24>=2e7); add('LISTSHORT',m,-1,hi72,gap=72)
# F4 retail LS extreme (30d percentile via rank)
def pctl(a,n=720):
    r=pd.DataFrame(a).rolling(n,min_periods=n//2); mu=r.mean().to_numpy(np.float32); sd=r.std().to_numpy(np.float32); return (a-mu)/sd
lsp=pctl(LS)
e20h=h['e20']
m=(lsp>=2.5)&(c<e20h)&(c<O); add('RETAILX',m,-1,hi6*1.003)
m=(lsp<=-2.5)&(c>e20h)&(c>O); add('RETAILX',m,1,lo6*0.997)
del lsp
# F5 top-trader fade: 72h change of TT percentile
ttc=TT/shift(TT,72)-1; ttp=pctl(ttc,2160)
m=(ttp>=2.5)&(c<O); add('TOPFADE',m,-1,hi6*1.003)
m=(ttp<=-2.5)&(c>O); add('TOPFADE',m,1,lo6*0.997)
del ttc,ttp
# F6 funding extremes (last settled rate, normalized to 8h)
from core import FU
FR=np.full((N,S),np.nan,np.float32)
for j,s in enumerate(SY):
    if s not in FU: continue
    ts,r=FU[s]; k=((ts-1-T_START)//H).astype(int); ok=(k>=0)&(k<N)
    if ok.sum()<2: continue
    dt=np.diff(ts,prepend=ts[0]-8*H)/H; dt=np.clip(dt,1,8)
    FR[k[ok],j]=(r*8/dt)[ok]
FR=pd.DataFrame(FR).ffill(limit=8).to_numpy(np.float32)
hi4=shift(rolling(Hh,4,'max'),1); lo4=shift(rolling(L,4,'min'),1)
m=(FR<=-0.0005)&(c>hi4); add('FUNDX',m,1,lo6*0.997)
m=(FR>=0.0005)&(c<lo4); add('FUNDX',m,-1,hi6*1.003)
# F8 OI flush long
oi24=OI/shift(OI,24)-1; p24=c/shift(c,24)-1
m=(oi24<=-0.2)&(p24<=-0.12)&(c>O); add('OIFLUSH',m,1,lo6*0.997)
np.save('FR.npy',FR)
E=pd.concat(ev,ignore_index=True); E.to_parquet('evB_raw.parquet')
