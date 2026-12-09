import numpy as np, pandas as pd
from core import SY,G,H,T_START,N
J={s:i for i,s in enumerate(SY)}
O=np.load('Fn/h_o.npy',mmap_mode='r'); C=np.load('Fn/h_c.npy',mmap_mode='r'); Q=np.load('Fn/h_q.npy',mmap_mode='r')
def bi(t): return int((t-T_START)//H)
PCT={'A':0.0575,'A_up':0.10,'B':0.0225,'DIP':0.075,'BS':0.015,'LH':0.02,'FL':0.02}
MAXC={'DIP':3,'BS':10,'LH':10,'FL':5}
PRIO={'A':0,'B':0,'A_up':0,'DIP':0,'BS':1,'LH':2,'FL':3}
def baseline():
    t=pd.read_csv('/home/claude/pub/market-data/加碼重跑_1207/v13加三策略_逐筆.csv')
    t=t[['strategy','symbol','entry_t','exit_t','d','R','lev']].copy()
    # infer side
    sides=[]
    for r in t.itertuples():
        j=J[r.symbol]; a=bi(r.entry_t); b=bi(r.exit_t)-1
        g=C[b,j]/O[a,j]-1
        sides.append(1 if abs(g-(r.R*r.d+0.004))<abs(-g-(r.R*r.d+0.004)) else -1)
    t['side']=sides; return t
def prep(t):
    t=t.copy(); t['j']=t.symbol.map(J); t['ia']=[bi(x) for x in t.entry_t]
    q=np.asarray(Q); c=np.asarray(C)
    med=[];v24=[];sig=[]
    for j,a in zip(t.j,t.ia):
        qq=q[max(0,a-24):a,j]; med.append(np.nanmedian(qq)); v24.append(np.nansum(qq))
        lr=np.diff(np.log(c[max(0,a-169):a,j])); sig.append(np.nanstd(lr)*np.sqrt(24))
    t['med']=med; t['v24']=v24; t['sig']=sig; t['e']=[O[a,j] for a,j in zip(t.ia,t.j)]
    return t
def run(t,exempt=('GOLD',),pct=PCT,maxc=MAXC,prio=PRIO,start=None,end=None,cash0=500.0,kill=0.6,cap=0.05,impact=1.0,verbose=False):
    t=t.copy()
    if start: t=t[t.entry_t>=start]
    if end: t=t[t.entry_t<end]
    t['p']=t.strategy.map(prio); t=t.sort_values(['entry_t','p','symbol']).reset_index(drop=True)
    cash=cash0; peak=cash0; mdd=0; killed=False
    openp=[]
    taken=[]
    c=C
    hours=np.arange(bi(t.entry_t.min()),bi(max(t.exit_t.max(),t.entry_t.max()))+1)
    ent=t.groupby('ia').indices
    eq_hist=[]
    def close_upto(T):
        nonlocal cash
        keep=[]
        for p in openp:
            if p['exit_t']<=T:
                N_=p['N']; imp=impact*2*p['sig']*np.sqrt(N_/max(p['v24'],1))*N_ if p['v24']>0 and p['sig']==p['sig'] else 0
                pnl=p['R']*p['risk']-imp; cash+=pnl; taken.append((p['k'],pnl,p['risk'],cash))
            else: keep.append(p)
        openp[:]=keep
    for h in hours:
        th=T_START+h*H
        if h in ent and not killed:
            for k in ent[h]:
                r=t.iloc[k]
                close_upto(r.entry_t)
                if any(p['sym']==r.symbol for p in openp): continue
                if r.strategy in maxc and sum(p['st']==r.strategy for p in openp)>=maxc[r.strategy]: continue
                if len(openp)>=30: continue
                risk=cash*pct[r.strategy]; N_=risk/r.d
                cp=(cap*r.med if r.med==r.med else 0) if r.strategy!='GOLD' else 1e18
                if N_>cp: N_=cp; risk=N_*r.d
                if risk<=0: continue
                if r.strategy=='GOLD' and r.d<=0: continue
                lev=r.lev; mg=N_/lev
                if sum(p['mg'] for p in openp)+mg>0.68*cash: continue
                if r.strategy not in exempt and sum(p['risk'] for p in openp if p['st'] not in exempt)+risk>0.40*cash: continue
                openp.append(dict(k=k,sym=r.symbol,st=r.strategy,exit_t=r.exit_t,R=r.R,risk=risk,N=N_,mg=mg,sig=r.sig,v24=r.v24,j=r.j,e=r.e,side=r.side))
        close_upto(th+H)
        # hourly equity at close of bar h
        u=0
        for p in openp:
            px=c[h,p['j']] if p['j']>=0 else np.nan
            if p['j']>=0 and px==px: u+=p['side']*(px/p['e']-1)*p['N']
        eq=cash+u; peak=max(peak,eq); dd=1-eq/peak; mdd=max(mdd,dd)
        if dd>=kill: killed=True
        eq_hist.append((th+H,eq))
    tk=pd.DataFrame(taken,columns=['k','pnl','risk','cash']).set_index('k')
    out=t.join(tk,how='inner')
    return cash,mdd,out,pd.DataFrame(eq_hist,columns=['t','eq'])
if __name__=='__main__':
    import time; t0=time.time()
    b=prep(baseline()); b.to_parquet('base.parquet')
    cash,mdd,out,eq=run(b)
    print('baseline',round(cash),round(mdd*100,1),len(out),time.time()-t0)
    print(out.groupby('strategy').pnl.agg(['size','sum']).round(0))
