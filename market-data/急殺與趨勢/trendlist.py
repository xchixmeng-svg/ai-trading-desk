import numpy as np, pandas as pd
rows=[]
for s in ['BTCUSDT','ETHUSDT']:
    a=np.load(f'/home/claude/h1/{s}.npy')
    dd=pd.DataFrame(a[:,1:5],index=pd.to_datetime(a[:,0],unit='ms'),columns=list('ohlc')).resample('1D').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna()
    rel=(dd.c/dd.c.rolling(50).mean()-1); X,Y,stp=0.10,0.02,0.10
    inpos=False
    for i in range(51,len(dd)-1):
        r=rel.iloc[i]
        if not inpos and r>X: e=dd.o.iloc[i+1]; st=e*(1-stp); inpos=True; t0=dd.index[i+1]; continue
        if inpos:
            if dd.l.iloc[i]<=st: rows.append((s,t0,dd.index[i]+pd.Timedelta(days=1),min(st,dd.o.iloc[i])/e-1,'停損')); inpos=False; continue
            if r<Y: rows.append((s,t0,dd.index[i+1],dd.o.iloc[i+1]/e-1,'跌回均線')); inpos=False
    if inpos: rows.append((s,t0,dd.index[-1],dd.c.iloc[-1]/e-1,'持有中'))
d=pd.DataFrame(rows,columns=['sym','t0','t1','ret','why']); d['R']=(d.ret-0.004)/0.10
d.to_csv('trend_trades.csv',index=False); print(d.round(3).to_string())
