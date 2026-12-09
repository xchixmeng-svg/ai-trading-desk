import pandas as pd, numpy as np, acct, ls
b=pd.read_parquet('base.parquet')
ts=lambda s:pd.Timestamp(s).value//10**6
END=ts('2026-11-01')
P=[(None,None),(None,ts('2024-01-01')),(ts('2024-01-01'),None)]
def acc(t,pct):
    t=acct.prep(t[t.entry_t<END].drop(columns=['j','i','rel','age_d'],errors='ignore'))
    x=pd.concat([b,t],ignore_index=True)
    PC=dict(acct.PCT,LS=pct); MX=dict(acct.MAXC,LS=10); PR=dict(acct.PRIO,LS=4)
    out=[]
    for a,z in P:
        cash,mdd,o,eq=acct.run(x,pct=PC,maxc=MX,prio=PR,start=a,end=z); out.append(f'{cash:>11,.0f}/{mdd*100:.0f}%')
    return out
def per(t):
    t=t[t.entry_t<END]; A=t[t.entry_t<ts('2024-01-01')]; Bb=t[t.entry_t>=ts('2024-01-01')]
    return f'n={len(t)} A {len(A)} {A.R.mean():+.2f} B {len(Bb)} {Bb.R.mean():+.2f}'
center=dict(amin=72,amax=720,lb=72,vmin=2e7,dmax=0.35,mode=1,tgt=2.0,maxb=336,relmax=0.10)
var=[{},dict(relmax=9),dict(relmax=0.05),dict(relmax=0.15),dict(amax=336),dict(amax=1080),dict(amin=24),dict(amin=168),
     dict(lb=48),dict(lb=120),dict(tgt=1.5),dict(tgt=3.0),dict(mode=0),dict(mode=2),dict(maxb=168),dict(maxb=720),
     dict(vmin=1e7),dict(vmin=5e7),dict(dmax=0.25),dict(cost=0.010)]
print('baseline           2,858,319/46%  9,141/46%  293,347/51%')
for v in var:
    p=dict(center,**v); t=ls.gen(**p)
    print(v or 'center',per(t),'| 2%:',acc(t,0.02),'| 3%:',acc(t,0.03),flush=True)
