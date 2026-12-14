import pandas as pd, numpy as np, glob, sys
H=3_600_000
T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6); T1=int(pd.Timestamp('2026-12-01',tz='UTC').value//10**6)
fs=sorted(glob.glob(sys.argv[1]+'/*.parquet'))
dfs=[pd.read_parquet(f,columns=['symbol','open_time','open','high','low','close','quote_volume']) for f in fs]
d=pd.concat(dfs,ignore_index=True)
SY=sorted(d.symbol.unique()); J={s:i for i,s in enumerate(SY)}
N=(T1-T0)//H
X=np.full((5,N,len(SY)),np.nan,np.float32)
i=((d.open_time.values-T0)//H).astype(np.int64); j=d.symbol.map(J).values
ok=(i>=0)&(i<N)
for k,c in enumerate(['open','high','low','close','quote_volume']):
    X[k,i[ok],j[ok]]=d[c].values[ok]
# MDTUSDT after 2026-10-21 is another product
if 'MDTUSDT' in J:
    a=(int(pd.Timestamp('2026-10-21',tz='UTC').value//10**6)-T0)//H; X[:,a:,J['MDTUSDT']]=np.nan
np.save('/home/claude/work/X.npy',X); pd.Series(SY).to_csv('/home/claude/work/SY.csv',index=False)
print(X.shape, len(d))
