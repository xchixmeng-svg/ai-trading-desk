import pandas as pd, numpy as np, acct, ls
b=pd.read_parquet('base.parquet')
g=pd.read_parquet('gold_trades.parquet')
def lev(d):
    for L in (50,25,20,10,5,3):
        if 1/L-0.005>=1.2*d: return L
    return 1
gt=pd.DataFrame({'strategy':'GOLD','symbol':'XAUUSDT','entry_t':g.entry_t,'exit_t':g.exit_t,'d':g.d,'R':g.R,'lev':g.d.apply(lev),'side':g.side,
  'j':-1,'ia':((g.entry_t-acct.T_START)//acct.H).astype(int),'med':np.nan,'v24':np.inf,'sig':0.0,'e':g.e})
END=pd.Timestamp('2026-11-01').value//10**6
gt=gt[gt.entry_t<END]
t=ls.gen(); lt=acct.prep(t.drop(columns=['j','i','rel','age_d','e','stop','px'])); lt=lt[lt.entry_t<END]
PC=dict(acct.PCT,LS=0.02,GOLD=0.05); MX=dict(acct.MAXC,LS=10,GOLD=1); PR=dict(acct.PRIO,LS=4,GOLD=5)
ts=lambda s:pd.Timestamp(s).value//10**6
P=[('全期 2020-09~2026-10',None,None),('有黃金這段 2025-06~2026-10',ts('2025-06-01'),None),('2025',ts('2025-01-01'),ts('2026-01-01')),('2026 到10月',ts('2026-01-01'),None),('2024~2026-10',ts('2024-01-01'),None)]
for name,x in [('v13+3',b),('v13+3+黃金',pd.concat([b,gt])),('v13+3+黃金+新幣做空',pd.concat([b,gt,lt]))]:
    res=[]
    for nm,a,z in P:
        cash,mdd,o,eq=acct.run(x.reset_index(drop=True),pct=PC,maxc=MX,prio=PR,start=a,end=z)
        res.append(f'{nm}: {cash:,.0f}U/{mdd*100:.0f}% 黃金{(o.strategy=="GOLD").sum()} 新幣{(o.strategy=="LS").sum()} 其他{(~o.strategy.isin(["GOLD","LS"])).sum()}')
    print(name); [print('  ',r) for r in res]
