import numpy as np, pandas as pd
from core import X,N,SY,H
def agg(k):
    n=N//k; x=np.asarray(X[:n*k]).reshape(n,k,len(SY),5)
    o=x[:,0,:,0].copy(); h=np.nanmax(x[:,:,:,1],1); l=np.nanmin(x[:,:,:,2],1); c=x[:,-1,:,3].copy(); q=np.nansum(x[:,:,:,4],1)
    full=~np.isnan(x[:,:,:,3]).any(1)
    for a in (o,h,l,c,q): a[~full]=np.nan
    return o,h,l,c,q
def ema(a,n): return pd.DataFrame(a).ewm(span=n,adjust=False,ignore_na=True).mean().to_numpy(np.float32)
def rsi(c,n=14):
    d=np.diff(c,axis=0,prepend=np.nan); up=np.where(d>0,d,0.0); dn=np.where(d<0,-d,0.0)
    up[np.isnan(d)]=np.nan; dn[np.isnan(d)]=np.nan
    au=pd.DataFrame(up).ewm(alpha=1/n,adjust=False,ignore_na=True).mean().to_numpy(); ad=pd.DataFrame(dn).ewm(alpha=1/n,adjust=False,ignore_na=True).mean().to_numpy()
    return (100-100/(1+au/np.maximum(ad,1e-12))).astype(np.float32)
def atr(h,l,c,n=14):
    pc=np.vstack([np.full((1,c.shape[1]),np.nan),c[:-1]])
    tr=np.nanmax(np.stack([h-l,np.abs(h-pc),np.abs(l-pc)]),0); tr[np.isnan(c)]=np.nan
    return pd.DataFrame(tr).ewm(alpha=1/n,adjust=False,ignore_na=True).mean().to_numpy(np.float32)
def build():
    F={}
    for name,k in (('h',1),('h4',4),('d',24)):
        o,h,l,c,q=agg(k)
        e12,e26=ema(c,12),ema(c,26); m=e12-e26; sig=pd.DataFrame(m).ewm(span=9,adjust=False,ignore_na=True).mean().to_numpy(np.float32)
        F[name]=dict(o=o.astype(np.float32),h=h.astype(np.float32),l=l.astype(np.float32),c=c.astype(np.float32),q=q.astype(np.float32),
          e20=ema(c,20),e50=ema(c,50),e200=ema(c,200),macd=m,hist=m-sig,rsi=rsi(c),atr=atr(h,l,c))
    return F
