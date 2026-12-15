import pandas as pd, numpy as np
import pickle
Z=pd.read_pickle('/home/claude/work/shortfp.pkl'); b=Z[Z.st=='BS'].copy(); b['yr']=b.t.dt.year
print(b.groupby(['yr','費率負']).R.agg(n='size',avg='mean').round(2).unstack().to_string())
neg=set(zip(b[b.費率負].sym,b[b.費率負].t))
exec(open('/home/claude/work/replay.py').read().split("if __name__")[0])
def drop(df): return (df.strategy=='BS') & pd.Series([(s,pd.to_datetime(t,unit='ms')) in neg for s,t in zip(df.symbol,df.entry_t)],index=df.index)
ts=lambda y:int(pd.Timestamp(f'{y}-01-01',tz='UTC').value//10**6)
for lab,f in (('含跌破做空（現行）',None),('跌破做空：資金費負不空',drop)):
    A,out,ch,eq=run('research',True,pump=False,keep_bs=True,drop=f); ys=[]
    for y in range(2022,2027):
        a,*_=run('research',True,start=ts(y),end=ts(y+1),pump=False,keep_bs=True,drop=f); ys.append(f'{y}:{a.cash:,.0f}/{a.mdd*100:.0f}%')
    print(f'{lab}: 全期 {A.cash:,.0f}U 回撤{A.mdd*100:.0f}% |',' '.join(ys),flush=True)
