import numpy as np, pandas as pd, os, glob
H=3600000
top=pd.read_parquet('/home/claude/k5/top100_4h.parquet')
RANK={}
for ts,s,r in zip(top.ts.values,top.symbol.values,top['rank'].values): RANK[(int(ts),s)]=r
sy=pd.read_csv('/home/claude/k5/symbols.csv').set_index('symbol').first_open_time
b=np.load('/home/claude/h1/BTCUSDT.npy')
bd=pd.Series(b[:,4],index=pd.to_datetime(b[:,0],unit='ms')).resample('1D').last()
REL=(bd/bd.rolling(50).mean()-1).shift(1)   # usable from next day
REL.index=(REL.index.astype('datetime64[ms]').astype('int64'))
B30=(bd/bd.shift(30)-1).shift(1); B30.index=REL.index
SYMS=sorted(x[:-4] for x in os.listdir('/home/claude/h1'))
def ema(x,n): return pd.Series(x).ewm(span=n,adjust=False).mean().values
def atr(h,l,c,n=14):
    tr=np.maximum(h-l,np.maximum(abs(h-np.r_[c[0],c[:-1]]),abs(l-np.r_[c[0],c[:-1]])))
    return pd.Series(tr).ewm(alpha=1/n,adjust=False).mean().values
def walk(o,h,l,c,j,e,d,mode,par,maxh=720):
    end=min(len(c),j+maxh); hh=h[j:end]; ll=l[j:end]; oo=o[j:end]
    st0=e*(1-d)
    if mode=='R':
        tp=e*(1+par*d)
        ks=np.nonzero(ll<=st0)[0]; kt=np.nonzero(hh>=tp)[0]
        a=ks[0] if len(ks) else 10**9; bb=kt[0] if len(kt) else 10**9
        if a==bb==10**9: return end-1-j, c[end-1]
        if a<=bb: return a, min(st0,oo[a])
        return bb, tp
    # trail by initial risk (v13 style), stop updated from previous bars' best
    best=np.maximum.accumulate(hh); prevbest=np.r_[e,best[:-1]]; prevbest=np.maximum(prevbest,e)
    m=np.where(prevbest>=e*(1+2*d),par,1.0)
    line=np.maximum.accumulate(np.maximum(st0,prevbest*(1-m*d)))
    ks=np.nonzero(ll<=line)[0]
    if not len(ks): return end-1-j, c[end-1]
    k=ks[0]; return k, min(line[k],oo[k])
def gen(fam,p):
    out=[]
    for s in SYMS:
        a=np.load(f'/home/claude/h1/{s}.npy')
        if len(a)<800: continue
        t,o,h,l,c,v=a.T
        known=t+H
        rel=REL.reindex((known//86400000*86400000).astype('int64')).values
        ok=rel>p['rel']
        if fam=='pull':
            e50=ema(c,50); e200=ema(c,200)
            sig=ok&(c>e200)&(e50>e200)&(np.r_[np.inf,l[:-1]]<=np.r_[np.inf,e50[:-1]])&(c>np.r_[np.inf,h[:-1]])&(c>e50)
            lowN=pd.Series(l).rolling(12).min().values
            dist=1-lowN*(1-0.005)/c
        elif fam=='don':
            hiN=pd.Series(h).shift(1).rolling(p['n']).max().values
            va=pd.Series(v).shift(1).rolling(p['n']).mean().values
            A=atr(h,l,c)
            sig=ok&(c>hiN)&(v>=p['vol']*va)
            dist=p['k']*A/c
        elif fam=='mom':
            r=c/np.r_[np.full(p['n'],np.nan),c[:-p['n']]]-1
            sig=ok&(((t+H)%86400000)==0)
            dist=np.full(len(c),p['d'])
            moms=r
        idx=np.nonzero(sig)[0]; busy=-1
        for i in idx:
            if i<=busy or i+1>=len(c) or t[i+1]!=t[i]+H: continue
            slot=int(known[i]//(4*H)*(4*H)); rk=RANK.get((slot,s))
            if rk is None or rk>=p['top']: continue
            if (known[i]-sy.get(s,known[i]))/864e5<120: continue
            d=dist[i]
            if not (0.005<d<0.25): continue
            rec=dict(sym=s,sig_t=t[i],rel=rel[i])
            if fam=='mom': rec['mom']=moms[i]; rec['i']=i
            j=i+1; e=o[j]
            k,x=walk(o,h,l,c,j,e,d,p['exit'],p['ep'])
            rec.update(entry_t=t[j],exit_t=t[j+k]+H,e=e,d=d,ret=x/e-1)
            out.append(rec); busy=j+k if fam!='mom' else i
    d=pd.DataFrame(out)
    if fam=='mom' and len(d):  # keep top-K momentum per day
        d=d.sort_values(['sig_t','mom'],ascending=[True,False]).groupby('sig_t').head(p['K'])
        d=d[d.mom>0]
    return d
def stat(d,cost=0.006):
    if not len(d): return 'none'
    d=d.copy(); d['R']=(d.ret-cost)/d.d; y=pd.to_datetime(d.entry_t,unit='ms').dt.year
    ys=' '.join(f"{yy%100}:{len(g)}/{g.mean():+.2f}" for yy,g in d.R.groupby(y))
    return f"n{len(d)} 前{d.R[y<=2023].mean():+.2f} 後{d.R[y>=2024].mean():+.2f} win{(d.R>0).mean():.0%} | {ys}"
