import pandas as pd, numpy as np, os, subprocess, sys
E=pd.read_pickle('events_research.pkl'); H=3_600_000
T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
E['ts']=T0+(E.i+1)*H
win=[(r.symbol,r.ts-26*H,r.ts+(24+168+2)*H) for r in E.itertuples()]
months=sorted(set(pd.to_datetime([w[1] for w in win]+[w[2] for w in win],unit='ms').strftime('%Y-%m'))|
              set(pd.to_datetime([w[1]+k*86_400_000 for w in win for k in range(9)],unit='ms').strftime('%Y-%m')))
out=[]
for m in months:
    f=f'/home/claude/data/m5_{m}.parquet'
    r=subprocess.run(['curl','-sSL','-f','-o',f,f'https://github.com/xchixmeng-svg/ai-trading-desk/releases/download/m-{m}/klines_5m.parquet'])
    if r.returncode: print('miss',m,flush=True); continue
    syms=sorted({w[0] for w in win})
    d=pd.read_parquet(f,columns=['symbol','open_time','open','high','low','close','quote_volume'],filters=[('symbol','in',syms)])
    keep=np.zeros(len(d),bool)
    for s,a,b in win:
        keep|=((d.symbol==s)&(d.open_time>=a)&(d.open_time<b)).values
    out.append(d[keep]); os.remove(f); print(m,keep.sum(),flush=True)
D=pd.concat(out).drop_duplicates(['symbol','open_time']).sort_values(['symbol','open_time'])
D.to_parquet('/home/claude/work/m5_events.parquet'); print(len(D))
