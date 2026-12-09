import numpy as np, pandas as pd
from core import SY,G,H,N,T_START,B,fund
from sim import run as simrun
O=np.load('Fn/h_o.npy'); Hh=np.load('Fn/h_h.npy'); L=np.load('Fn/h_l.npy'); C=np.load('Fn/h_c.npy'); Q=np.load('Fn/h_q.npy')
FIRST=np.array([int((B[s][0,0]-T_START)//H) for s in SY])
dc=np.load('Fn/d_c.npy'); bt=SY.index('BTCUSDT'); bc=dc[:,bt].astype(float)
REL=bc/pd.Series(bc).rolling(50).mean().to_numpy()-1
z=np.zeros(N,np.int8)
def gen(amin=72,amax=720,lb=72,vmin=2e7,dmax=0.35,mode=1,tgt=2.0,maxb=336,gap=72,cost=0.006,relmax=0.10,relmin=-9):
    rows=[]
    for j,s in enumerate(SY):
        f=FIRST[j]
        if f<0 or f+amin>=N: continue
        a=max(f+amin,lb+1); b=min(N-2,f+amax)
        last=-10**9
        for i in range(a,b+1):
            if i<last+gap: continue
            c=C[i,j]
            if not c>0: continue
            lo=np.nanmin(L[i-lb:i,j])
            if not c<lo: continue
            v24=np.nansum(Q[i-23:i+1,j])
            if v24<vmin: continue
            kd=(i+1)//24-1; rel=REL[kd] if kd>=0 else np.nan
            if not (relmin<=rel<relmax): continue
            stop=np.nanmax(Hh[i-lb+1:i+1,j]); e=O[i+1,j]
            if not e>0: continue
            d=(stop-e)/e
            if d<=0.005 or d>dmax: continue
            k,px=simrun(O,Hh,L,C,j,i+1,-1,stop,mode,maxb,tgt,z)
            if k<0: continue
            ret=-(px/e-1)-cost-fund(s,int(G[i+1]),int(G[k]+H),-1)
            rows.append((s,j,i,int(G[i+1]),int(G[k]+H),d,ret/d,rel,(i-f)/24,e,stop,px))
            last=i
    t=pd.DataFrame(rows,columns=['symbol','j','i','entry_t','exit_t','d','R','rel','age_d','e','stop','px'])
    t['strategy']='LS'; t['side']=-1; t['lev']=np.clip((0.8/t.d).astype(int),1,10)
    return t
if __name__=='__main__':
    t=gen(); t['yr']=pd.to_datetime(t.entry_t,unit='ms').dt.year
    print(len(t), t.R.mean()); print(t.groupby('yr').R.agg(['size','mean']).round(2))
