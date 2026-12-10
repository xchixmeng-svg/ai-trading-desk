import numpy as np, pandas as pd, glob, os, sys
from numpy.lib.stride_tricks import sliding_window_view as sw
top=pd.read_parquet('/home/claude/k5/top100_4h.parquet'); top=top[top['rank']<100]
TOPSET=set(zip(top.ts.values,top.symbol.values))
B=300_000; H4=4*3600_000
def run(sym,ctx=0.25,drop=0.025,buf=0.05,R=3,hold=2016):
    fs=sorted(glob.glob(f'/home/claude/sym/{sym}/*.npy'))
    a=np.concatenate([np.load(f) for f in fs]); a=a[np.argsort(a[:,0])]
    t,o,h,l,c,qv=a.T; n=len(t)
    if n<900: return []
    H72=pd.Series(h).shift(1).rolling(864,min_periods=800).max().values
    wh=sw(h,6); wl=sw(l,6); wt=sw(t,6)
    jh=wh.argmax(1); jl=wl.argmin(1); H6=wh.max(1); L6=wl.min(1)
    cont=(wt[:,5]-wt[:,0])==5*B
    pad=lambda x: np.concatenate([np.full(5,np.nan if x.dtype.kind=='f' else 0),x])
    jh,jl,H6,L6,cont=[pad(x.astype(float)) for x in (jh,jl,H6,L6,cont)]
    sig=(cont==1)&(jl>jh)&((H6-L6)/H6>=drop)&(jl>=4)&(c>o)&(c<=L6*1.015)&(c<=H72*(1-ctx))
    sig[-2:]=False
    out=[];busy=-1
    for i in np.nonzero(sig)[0]:
        if i<=busy: continue
        known=t[i]+B; slot=known//H4*H4
        if (slot,sym) not in TOPSET: continue
        j=i+1
        if t[j]!=t[i]+B: continue
        e=o[j]; st=L6[i]*(1-buf)
        if st>=e: continue
        tp=e+R*(e-st); d=(e-st)/e
        end=min(n,j+hold); hl=l[j:end]; hh=h[j:end]
        ks=np.nonzero(hl<=st)[0]; kt=np.nonzero(hh>=tp)[0]
        k_s=ks[0] if len(ks) else 10**9; k_t=kt[0] if len(kt) else 10**9
        if k_s==10**9 and k_t==10**9: k=end-1-j; x=c[end-1]; why='time'
        elif k_s<=k_t: k=k_s; x=min(st,o[j+k]); why='stop'
        else: k=k_t; x=tp; why='tp'
        # gaps in data during hold -> fine (prices still real)
        mae=hl[:k+1].min()/e-1
        out.append((sym,t[i],t[j],t[j+k]+B,e,st,tp,x,d,x/e-1,why,mae))
        busy=j+k
    return out
if __name__=='__main__':
    syms=sorted(os.listdir('/home/claude/sym')); rows=[]
    for s in syms: rows+=run(s)
    d=pd.DataFrame(rows,columns=['sym','sig_t','entry_t','exit_t','e','st','tp','x','d','ret','why','mae'])
    d.to_csv('flush_trades.csv',index=False); print(len(d))
