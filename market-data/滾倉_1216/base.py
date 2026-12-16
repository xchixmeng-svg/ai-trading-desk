import numpy as np,pandas as pd
from load import load_meta,months,fetch
H=3600000;H4=4*H;D=24*H
ts=lambda s:int(pd.Timestamp(s,tz="UTC").timestamp()*1000)
NC=set(open("noncrypto.txt").read().split()); C=["symbol","open_time","open","high","low","close","quote_volume"]
L=[]
for m in months("2020-01","2026-11"):
    x=pd.read_parquet(fetch(f"m-{m}","klines_1h.parquet"),columns=C); L.append(x)
L.append(pd.read_parquet("dec.parquet")[C]); 
for x in L: x["symbol"]=x.symbol.astype("category")
cats=sorted(set().union(*[set(x.symbol.cat.categories) for x in L]))
k=pd.concat([x.assign(symbol=pd.Categorical(x.symbol,categories=cats),open_time=x.open_time.astype("int64")) for x in L],ignore_index=True); del L
k=k[~k.symbol.isin(NC)].drop_duplicates(["symbol","open_time"]).sort_values(["symbol","open_time"])
B={s:g[C[1:]].to_numpy("float64") for s,g in k.groupby("symbol",observed=True)}; del k
B['MDTUSDT']=B['MDTUSDT'][B['MDTUSDT'][:,0]<ts('2026-10-21')]
T0=ts("2020-01-01");T1=ts("2026-12-15");nh=(T1-T0)//H;syms=sorted(B)
Q=np.zeros((nh+1,len(syms)),np.float64);P=np.zeros((nh+1,len(syms)),np.float32)
for j,s in enumerate(syms):
    a=B[s];ii=((a[:,0]-T0)//H).astype(int);ok=(ii>=0)&(ii<nh);Q[ii[ok]+1,j]=a[ok,5];P[ii[ok]+1,j]=1
np.cumsum(Q,0,out=Q);P=np.cumsum(P,0,dtype=np.float64).astype(np.int32)
TOP={};NUM={}
for t in range(T0+720*H,T1+1,H4):
    r=(t-T0)//H;v=np.where(P[r]-P[r-720]>=720,Q[r]-Q[r-720],-1);o=np.argsort(-v);TOP[t]={syms[j]:n+1 for n,j in enumerate(o[:100]) if v[j]>0};NUM[t]=(v>0).sum()
del Q,P
first=dict(zip(*load_meta("symbols.csv")[["symbol","first_open_time"]].T.values)); btc=B["BTCUSDT"]
def hammer(o,h,l,c):
    rg=h-l
    if rg<=0:return False
    b=abs(c-o);u=h-max(o,c);w=min(o,c)-l
    return w>=2*b and u<=max(b,.15*rg) and w>=.5*rg
def below(t):
    i=np.searchsorted(btc[:,0],t)-1; return btc[i,4]<btc[i::-24,4][:51].mean()
