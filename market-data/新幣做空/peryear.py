import pandas as pd, numpy as np, acct, ls
b=pd.read_parquet('base.parquet')
t=ls.gen(); tt=acct.prep(t.drop(columns=['j','i','rel','age_d']))
x=pd.concat([b,tt[tt.entry_t<pd.Timestamp('2026-11-01').value//10**6]],ignore_index=True)
PC=dict(acct.PCT,LS=0.02); MX=dict(acct.MAXC,LS=10); PR=dict(acct.PRIO,LS=4)
ts=lambda s:pd.Timestamp(s).value//10**6
rows=[]
for y in range(2020,2027):
    a=ts(f'{y}-01-01') if y>2020 else ts('2020-09-01'); z=ts(f'{y+1}-01-01') if y<2026 else ts('2026-11-01')
    c0,m0,o0,_=acct.run(b,start=a,end=z); c1,m1,o1,_=acct.run(x,pct=PC,maxc=MX,prio=PR,start=a,end=z)
    rows.append((y,round(c0),round(m0*100),round(c1),round(m1*100),(o1.strategy=='LS').sum()))
print(pd.DataFrame(rows,columns=['年','v13+3','回撤%','+新幣做空','回撤%','LS筆數']).to_string(index=False))
