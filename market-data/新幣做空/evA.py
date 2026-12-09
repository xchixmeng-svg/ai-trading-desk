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
c=C; e20_4=asof('h4','e20',K4); e50_4=asof('h4','e50',K4); e50_4p=asof('h4','e50',K4-6); c4=asof('h4','c',K4)
lo6=rolling(L,6,'min'); hi6=rolling(Hh,6,'max')
# F1 pullback
m=(c4>e50_4)&(e50_4>e50_4p)&(e20_4>e50_4)&(L<=e20_4)&(c>e20_4)&(c>O)
add('PULLBACK',m,1,lo6)
m=(c4<e50_4)&(e50_4<e50_4p)&(e20_4<e50_4)&(Hh>=e20_4)&(c<e20_4)&(c<O)
add('PULLBACK',m,-1,hi6)
del e20_4,e50_4p,c4
# F2 donchian daily 20d (evaluate at daily close bars)
dc=F['d']['c']; dh=F['d']['h']; dl=F['d']['l']; datr=F['d']['atr']
hi20=pd.DataFrame(dh).shift(1).rolling(20,min_periods=20).max().to_numpy(); lo20=pd.DataFrame(dl).shift(1).rolling(20,min_periods=20).min().to_numpy()
isd=((ii+1)%24==0)[:,None]
kd=np.clip(KD,0,len(dc)-1)
m=isd&(dc[kd]>hi20[kd]); add('DONCH20',m,1,dc[kd]-2*datr[kd],gap=24*10)
m=isd&(dc[kd]<lo20[kd]); add('DONCH20',m,-1,dc[kd]+2*datr[kd],gap=24*10)
# F11 strong new 30d high on 1h with RS vs BTC
hi720=shift(rolling(Hh,720,'max'),1); lo720=shift(rolling(L,720,'min'),1)
bt=SY.index('BTCUSDT')
r7=c/shift(c,168)-1; rs=r7-r7[:,bt:bt+1]
e50_4=asof('h4','e50',K4)
m=(c>hi720)&(shift(c,1)<=hi720)&(rs>0.1)&(c>e50_4); add('NEWHIGH30',m,1,lo6*0+np.minimum(lo6,c*0.9),gap=72)
m=(c<lo720)&(shift(c,1)>=lo720)&(rs<-0.1)&(c<e50_4); add('NEWLOW30',m,-1,np.maximum(hi6,c*1.1),gap=72)
del hi720,lo720
# F12 bear-rally fade (1h): coin up >=15% from 72h low, touches 4h e50 from below, bearish 1h bar
lo72=rolling(L,72,'min')
m=(c<e50_4)&(Hh>=e50_4)&(c<O)&(Hh/lo72-1>=0.15)&(asof('h4','e50',K4)<asof('h4','e50',K4-6)); add('RALLYFADE',m,-1,hi6*1.003)
E=pd.concat(ev,ignore_index=True); E.to_parquet('evA_raw.parquet')
