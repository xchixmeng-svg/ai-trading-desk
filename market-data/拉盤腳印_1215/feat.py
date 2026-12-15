"""Pump footprints: every coin every 4h from 2022-01, features from the past only, label = pumps >=50% within the next 24h."""
import numpy as np, pandas as pd, glob
H=3_600_000; T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
X=np.load('/home/claude/work/X.npy',mmap_mode='r'); O,Hh,L,C,Q=[np.asarray(X[k]) for k in range(5)]
SY=pd.read_csv('/home/claude/work/SY.csv').iloc[:,0].tolist(); J={s:i for i,s in enumerate(SY)}; N,S=C.shape
def dense(files, tcol, cols):
    out={c:np.full((N,S),np.nan,np.float32) for c in cols}
    for f in sorted(glob.glob(files)):
        d=pd.read_parquet(f); d=d[d.symbol.isin(J)]
        i=((d[tcol].values-T0)//H).astype(np.int64); j=d.symbol.map(J).values; ok=(i>=0)&(i<N)
        for c in cols: out[c][i[ok],j[ok]]=d[c].values[ok]
    return out
M=dense('/home/claude/data/met/h_*.parquet','h',['sum_open_interest_value','count_long_short_ratio','sum_toptrader_long_short_ratio','sum_taker_long_short_vol_ratio'])
P=dense('/home/claude/data/met/p_*.parquet','open_time',['close'])['close']
F=dense('/home/claude/data/met/f_*.parquet','ts',['rate'])['rate']
F=pd.DataFrame(F).ffill(limit=24).to_numpy(np.float32)       # last funding settlement known
OI=pd.DataFrame(M['sum_open_interest_value']).ffill(limit=3).to_numpy(np.float32)
LS=pd.DataFrame(M['count_long_short_ratio']).ffill(limit=3).to_numpy(np.float32)
TP=pd.DataFrame(M['sum_toptrader_long_short_ratio']).ffill(limit=3).to_numpy(np.float32)
TK=pd.DataFrame(M['sum_taker_long_short_vol_ratio']).rolling(24,min_periods=12).mean().to_numpy(np.float32)
PR=pd.DataFrame(P).rolling(24,min_periods=12).mean().to_numpy(np.float32)
Cf=pd.DataFrame(C)
fut=Cf[::-1].rolling(24,min_periods=1).max()[::-1].shift(-1).to_numpy(np.float32)    # max close in next 24h
hi7=pd.DataFrame(Hh).rolling(168,min_periods=150).max().to_numpy(np.float32); lo7=pd.DataFrame(L).rolling(168,min_periods=150).min().to_numpy(np.float32)
hi1=pd.DataFrame(Hh).rolling(24,min_periods=20).max().to_numpy(np.float32); lo1=pd.DataFrame(L).rolling(24,min_periods=20).min().to_numpy(np.float32)
q24=pd.DataFrame(Q).rolling(24,min_periods=20).sum().to_numpy(np.float32); q7=pd.DataFrame(Q).rolling(168,min_periods=150).sum().to_numpy(np.float32)
q30=pd.DataFrame(Q).rolling(720,min_periods=600).sum().to_numpy(np.float32)
age=np.cumsum(~np.isnan(C),0)
start=(int(pd.Timestamp('2022-01-01',tz='UTC').value//10**6)-T0)//H
rows=[]
for i in range(start, N-25, 4):
    c=C[i]; ok=(~np.isnan(c))&(age[i]>=24*30)&(~np.isnan(OI[i]))&(~np.isnan(OI[i-72]))
    j=np.where(ok)[0]
    if not len(j): continue
    r=pd.DataFrame(dict(i=i,j=j,
        y=(fut[i,j]/c[j]-1>=0.5),fmax=fut[i,j]/c[j]-1,
        px72=c[j]/C[i-72,j]-1, px30d=c[j]/C[i-720,j]-1 if i>=720 else np.nan,
        oi72=OI[i,j]/OI[i-72,j]-1, oi24=OI[i,j]/OI[i-24,j]-1,
        ls=LS[i,j], ls72=LS[i,j]/LS[i-72,j]-1, top=TP[i,j], taker=TK[i,j],
        fund=F[i,j], prem=PR[i,j],
        squeeze=(hi1[i,j]-lo1[i,j])/(hi7[i,j]-lo7[i,j]), vol=q24[i,j]/(q7[i,j]/7), q30=q30[i,j],
        oi_mcap=OI[i,j]/(q30[i,j]/30)))
    rows.append(r)
D=pd.concat(rows,ignore_index=True); D['t']=pd.to_datetime(T0+D.i*H,unit='ms'); D['sym']=[SY[j] for j in D.j]
D.to_parquet('/home/claude/work/feat.parquet'); print(len(D),'pumps',int(D.y.sum()),'base rate',round(D.y.mean()*100,3),'%')
