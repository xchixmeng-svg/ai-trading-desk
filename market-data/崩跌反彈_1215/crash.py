import numpy as np, pandas as pd
exec(open('feat.py').read().split("Cf=pd.DataFrame(C)")[0])     # X, OI, LS, F, PR ... (F = last settled funding)
age=np.cumsum(~np.isnan(C),0)
btc=C[:,J['BTCUSDT']]
dead=np.zeros(S,bool)  # coins with no data in the last week = delisted
dead[np.isnan(C[-168:]).all(0)]=True
drop=C/O-1
ii,jj=np.where(drop<=-0.25)
rows=[]
last={}
for i,j in sorted(zip(ii,jj)):
    if i<200 or i>N-80: continue
    if j in last and i-last[j]<24: continue
    last[j]=i
    o,h,l,c=O[i,j],Hh[i,j],L[i,j],C[i,j]
    q=Q[i-24:i,j]; qm=np.nanmean(q)
    nxt=slice(i+1,i+25)
    rows.append(dict(i=i,j=j,sym=SY[j],t=pd.Timestamp(T0+i*H,unit='ms'),drop=c/o-1,wick=(c-l)/(o-l) if o>l else 0,
        age_d=age[i,j]/24, btc24=btc[i]/btc[i-24]-1, btc1=btc[i]/O[i,J['BTCUSDT']]-1, volx=Q[i,j]/qm if qm>0 else np.nan,
        pre7=O[i,j]/C[i-168,j]-1 if not np.isnan(C[i-168,j]) else np.nan, fund=F[i,j], ls=LS[i,j], dead=dead[j],
        up24=(np.nanmax(Hh[nxt,j])-c)/(o-c), dn24=(c-np.nanmin(L[nxt,j]))/(o-c), newlow24=np.nanmin(L[nxt,j])<l,
        c24=C[i+24,j]/c-1))
E=pd.DataFrame(rows); E.to_pickle('crash_events.pkl')
E['yr']=E.t.dt.year
print('事件',len(E),'| 每年',E.groupby('yr').size().to_dict())
print('下市的幣',int(E.dead.sum()))
for th in (-0.25,-0.30,-0.40):
    x=E[E.drop<=th]; print(f'跌>={-th:.0%}: {len(x)} 次 | 24h內反彈到跌幅一半以上 {(x.up24>=0.5).mean():.0%} | 24h內再破低 {x.newlow24.mean():.0%} | 24h後收盤 中位數{x.c24.median():+.1%} 平均{x.c24.mean():+.1%}')
