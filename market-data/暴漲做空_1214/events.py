"""暴漲事件 + 耗盡空訊號 + 馬丁第1手訊號（照線上 atd/trading_core/pumpshort.py 規則，1小時K）。"""
import numpy as np, pandas as pd, sys
MODE=sys.argv[1]
H=3_600_000
T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
X=np.load('/home/claude/work/X.npy',mmap_mode='r'); O,Hh,L,C,Q=[np.asarray(X[k]) for k in range(5)]
SY=pd.read_csv('/home/claude/work/SY.csv').iloc[:,0].tolist(); J={s:i for i,s in enumerate(SY)}
N=C.shape[0]
top=pd.read_parquet('/home/claude/data/meta/top100_4h.parquet')
top=top[top['rank']<100]
tops={t:set(g.symbol) for t,g in top.groupby('ts')}
tks=np.array(sorted(tops))
def universe(t_close):           # latest top-100 list published at or before the bar's close
    k=np.searchsorted(tks,t_close,side='right')-1
    return tops[tks[k]] if k>=0 else set()
valid=~np.isnan(C)
# contiguous: last 26 bars all present
cs=np.vstack([np.zeros((1,C.shape[1])),np.cumsum(valid,0)])
def contig(i,n): return (cs[i+1]-cs[i+1-n])==n
chg=np.full_like(C,np.nan); chg[24:]=C[24:]/C[:-24]-1
ev=[]; last_ev={}
for i in range(26,N):
    tc=T0+(i+1)*H
    U=[J[s] for s in universe(tc) if s in J]
    if not U: continue
    U=np.array(U); ok=U[contig(i,26)[U]]
    if len(ok)<6: continue
    if MODE=='research':      # previous hour ranked inside the previous top-100 list (12/14 research)
        Up=np.array([J[s] for s in universe(tc-H) if s in J]); okp=Up[contig(i-1,26)[Up]]
    else:                     # live code: previous hour ranked inside the current list
        okp=ok
    c0=chg[i,ok]; c1=chg[i-1,okp]
    g0=~np.isnan(c0); g1=~np.isnan(c1)
    r0=ok[g0][np.argsort(-c0[g0])[:5]]
    was=set(okp[g1][np.argsort(-c1[g1])[:5]])
    for j in r0:
        if j in was or chg[i,j]<0.5: continue
        if j in last_ev and i-last_ev[j]<24: continue      # one event per coin per 24 h
        last_ev[j]=i
        ev.append((i,j,float(chg[i,j])))
E=pd.DataFrame(ev,columns=['i','j','chg24']); E['symbol']=[SY[j] for j in E.j]
E['t']=[pd.Timestamp(T0+(i+1)*H,unit='ms',tz='UTC') for i in E.i]
E['mode']=MODE; E.to_pickle(f'/home/claude/work/events_{MODE}.pkl')
print(len(E)); print(E.groupby(E.t.dt.year).size().to_dict())
