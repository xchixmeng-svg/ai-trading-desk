import pandas as pd, numpy as np, heapq
from replay import base, load_new
PCT={'A_up':0.10,'A':0.0575,'B':0.0225,'DIP':0.075,'BS':0.015,'LH':0.02,'FL':0.02}
MAXO={'BS':10,'LH':10,'FL':5,'DIP':3}
ORDER=['A','B','A_up','DIP','BS','LH','FL','TREND','FLUSH']
def load_trend():
    d=pd.read_csv('trend_trades.csv')
    ms=lambda x: (pd.to_datetime(x).astype('datetime64[ms]').astype('int64'))
    return pd.DataFrame(dict(strategy='TREND',symbol=d.sym,entry_t=ms(d.t0),exit_t=ms(d.t1),d=0.10,lev=8,R=d.R,sigma=0.0,v24=1e15,med=1e15))
def run(extra={},start=500,t0=None,base_df=base):
    """extra: name -> dict(df, pct, maxo, own_cap or None(=inside 40% cap))"""
    b=base_df.copy(); b['med']=b.v24/24
    ev=pd.concat([b]+[v['df'] for v in extra.values()],ignore_index=True)
    if t0: ev=ev[ev.entry_t>=t0]
    ev=ev.assign(o=ev.strategy.map(ORDER.index)).sort_values(['entry_t','o','symbol']).reset_index(drop=True)
    pct=dict(PCT); maxo=dict(MAXO); own={}
    for k,v in extra.items(): pct[k]=v['pct']; maxo[k]=v.get('maxo',30); own[k]=v.get('own_cap')
    cash=start; opn=[]; heap=[]; taken=[]; peak=cash; mdd=0
    def close_until(t):
        nonlocal cash,peak,mdd
        while heap and heap[0][0]<=t:
            te,k,p=heapq.heappop(heap); opn.remove(p)
            imp=2*p['sigma']*np.sqrt(p['N']/p['v24'])*p['N']
            pnl=p['risk']*p['R']-imp; cash+=pnl; p['pnl']=pnl; p['cash_after']=cash; taken.append(p)
            peak=max(peak,cash); mdd=min(mdd,cash/peak-1)
    for k,r in enumerate(ev.itertuples()):
        close_until(r.entry_t); s=r.strategy
        if any(p['symbol']==r.symbol and p['strategy']==s for p in opn): continue
        if s not in ('TREND',) and any(p['symbol']==r.symbol for p in opn if p['strategy']!='TREND'): continue
        if sum(p['strategy']==s for p in opn)>=maxo.get(s,30) or len(opn)>=40: continue
        risk=cash*pct[s]; N=risk/r.d; Ncap=0.05*r.med
        if N>Ncap: N=Ncap; risk=N*r.d
        m=N/r.lev
        inside=[p['risk'] for p in opn if own.get(p['strategy']) is None]
        if own.get(s) is not None:
            bad=sum(p['risk'] for p in opn if p['strategy']==s)+risk>own[s]*cash
        else: bad=sum(inside)+risk>0.40*cash
        if sum(p['m'] for p in opn)+m>0.68*cash or bad: continue
        p=dict(strategy=s,symbol=r.symbol,entry_t=r.entry_t,exit_t=r.exit_t,R=r.R,risk=risk,N=N,m=m,sigma=r.sigma,v24=r.v24)
        opn.append(p); heapq.heappush(heap,(r.exit_t,k,p))
    close_until(10**15)
    return cash,mdd,pd.DataFrame(taken)
