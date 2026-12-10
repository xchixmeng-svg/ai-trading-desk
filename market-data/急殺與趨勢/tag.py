import pandas as pd, numpy as np, glob
d=pd.read_csv('flush_trades.csv')
a=np.concatenate([np.load(f) for f in sorted(glob.glob('/home/claude/sym/BTCUSDT/*.npy'))]); a=a[np.argsort(a[:,0])]
bt=pd.Series(a[:,4],index=a[:,0]); bh=pd.Series(a[:,2]).rolling(864,min_periods=800).max().values
bdd=pd.Series(a[:,4]/bh-1,index=a[:,0])
b24=pd.Series(a[:,4]/pd.Series(a[:,4]).shift(288).values-1,index=a[:,0])
i=np.searchsorted(a[:,0],d.sig_t.values)
d['btc_dd72']=bdd.values[i]; d['btc_24h']=b24.values[i]
top=pd.read_parquet('/home/claude/k5/top100_4h.parquet')
slot=((d.sig_t+300000)//14400000*14400000)
r=top.set_index(['ts','symbol'])['rank']
d['rank']=[r.get((s,y),np.nan) for s,y in zip(slot,d.sym)]
sy=pd.read_csv('/home/claude/k5/symbols.csv'); print(sy.columns.tolist())
fc=[c for c in sy.columns if 'first' in c][0]
first=sy.set_index('symbol')[fc]; d['age_d']=(d.sig_t-d.sym.map(first))/86400000
# how many coins flushing at the same time (same hour)
d['hour']=d.sig_t//3600000
d['nsame']=d.groupby('hour').sym.transform('nunique')
d.to_csv('flush_tagged.csv',index=False); print(d[['btc_dd72','btc_24h','rank','age_d','nsame']].describe().round(3))
