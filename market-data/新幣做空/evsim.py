import numpy as np, pandas as pd, sys
from core import N,SY,G,H,rank4,fund
from sim import run
O=np.load('Fn/h_o.npy'); Hh=np.load('Fn/h_h.npy'); L=np.load('Fn/h_l.npy'); C=np.load('Fn/h_c.npy')
R4=rank4(); FIRST=None
from core import B,T_START
FIRST=np.array([(B[s][0,0]-T_START)//H for s in SY])
E=pd.concat([pd.read_parquet('evA_raw.parquet'),pd.read_parquet('evB_raw.parquet')],ignore_index=True)
E['t']=G[E.i]+H
ok=np.array([f=='LISTSHORT' or (SY[j] in R4.get(t-t%(4*H),{}) and i-FIRST[j]>=720) for f,i,j,t in zip(E.fam,E.i,E.j,E.t)])
E=E[ok&(E.i+1<N)].reset_index(drop=True)
E['e']=O[E.i+1,E.j]; E['d']=(E.side*(E.e-E.stop)/E.e)
dmax=np.where(E.fam=='LISTSHORT',0.35,0.25)
E=E[(E.d>0.005)&(E.d<=dmax)].reset_index(drop=True)
MAXB={'PULLBACK':168,'DONCH20':1440,'NEWHIGH30':720,'NEWLOW30':720,'RALLYFADE':168,'LISTSHORT':336,'RETAILX':72,'TOPFADE':72,'FUNDX':48,'OIFLUSH':48}
z=np.zeros(N,np.int8); rows=[]
for r in E.itertuples():
    for mode in (0,1,2):
        k,px=run(O,Hh,L,C,r.j,r.i+1,r.side,r.stop,mode,MAXB[r.fam],2.0,z)
        if k<0: continue
        ret=r.side*(px/r.e-1)-0.006-fund(SY[r.j],int(G[r.i+1]),int(G[k]+H),r.side)
        rows.append((r.Index,mode,k,ret/r.d))
T=pd.DataFrame(rows,columns=['ev','mode','k','R'])
E.to_parquet('E.parquet'); T.to_parquet('T.parquet'); print(len(E),len(T))
