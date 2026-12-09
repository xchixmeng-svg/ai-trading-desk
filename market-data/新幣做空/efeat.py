import numpy as np, pandas as pd
from core import N,SY,G,H
E=pd.read_parquet('E.parquet')
i=E.i.to_numpy(); j=E.j.to_numpy(); s=E.side.to_numpy()
ii={'h':i,'h4':(i+1)//4-1,'d':(i+1)//24-1}
def A(tf,k): return np.load(f'Fn/{tf}_{k}.npy',mmap_mode='r')
Fe={}
for tf,k in ii.items():
    hist=A(tf,'hist'); macd=A(tf,'macd'); rsi=A(tf,'rsi'); c=A(tf,'c'); e50=A(tf,'e50'); e200=A(tf,'e200'); q=A(tf,'q')
    k=np.clip(k,1,len(c)-1); kp=k-1
    hv=hist[k,j]; Fe[f'{tf}_hist']=hv*s>0; Fe[f'{tf}_histup']=(hv-hist[kp,j])*s>0; Fe[f'{tf}_macd']=macd[k,j]*s>0
    r=rsi[k,j]; Fe[f'{tf}_rsihot']=np.where(s>0,r>70,r<30); Fe[f'{tf}_rsimid']=np.where(s>0,(r>50)&(r<=70),(r>=30)&(r<50))
    Fe[f'{tf}_rsicold']=np.where(s>0,r<30,r>70)
    Fe[f'{tf}_e50']=(c[k,j]-e50[k,j])*s>0; Fe[f'{tf}_e50e200']=(e50[k,j]-e200[k,j])*s>0
    qm=np.array([np.nanmean(q[max(0,kk-20):kk,jj]) for kk,jj in zip(k,j)])
    Fe[f'{tf}_volx']=q[k,j]>=2*qm
dc=A('d','c'); kd=np.clip(ii['d'],50,len(dc)-1); bt=SY.index('BTCUSDT')
bc=np.asarray(dc[:,bt],dtype=float); ma=pd.Series(bc).rolling(50).mean().to_numpy(); rel=bc/ma-1
vol=pd.Series(np.log(bc)).diff().rolling(14).std().to_numpy()*np.sqrt(365)
rv=rel[kd]; E['rel']=rv
for a,b,nm in [(-9,-.2,'rel_lt-20'),(-.2,-.1,'rel_-20_-10'),(-.1,-.02,'rel_-10_-2'),(-.02,0,'rel_-2_0'),(0,.1,'rel_0_10'),(.1,9,'rel_gt10')]:
    Fe[nm]=(rv>=a)&(rv<b)
Fe['btc_up']=(rv>0); Fe['btc_dir']=rv*s>0
Fe['btcvol_hi']=vol[kd]>0.8
c=A('h','c')
c30=c[np.clip(i-720,0,None),j]; c7=c[np.clip(i-168,0,None),j]; ci=c[i,j]
b7=c[np.clip(i-168,0,None),bt]; bi=c[i,bt]
Fe['r30_dir']=(ci/c30-1)*s>0; Fe['rs7_dir']=((ci/c7)-(bi/b7))*s>0
M=np.load('metr.npz'); LS,TT,OI,TK=M['LS'],M['TT'],M['OI'],M['TK']
ls=LS[i,j]; Fe['retail_contra']=np.where(s>0,ls<=1.0,ls>=2.0)
tt=TT[i,j]; Fe['top_with']=np.where(s>0,tt>1,tt<1)&~np.isnan(tt); Fe['top_against']=np.where(s>0,tt<1,tt>1)&~np.isnan(tt)
oi=OI[i,j]/OI[np.clip(i-24,0,None),j]-1; Fe['oi_up']=oi>0.05; Fe['oi_dn']=oi<-0.05
FR=np.load('FR.npy',mmap_mode='r'); fr=FR[i,j]; Fe['fund_ok']=fr*s<=0
tk=np.array([np.nanmean(TK[max(0,a-3):a+1,b]) for a,b in zip(i,j)]); Fe['taker_dir']=np.where(s>0,tk>1,tk<1)
FE=pd.DataFrame(Fe); FE.to_parquet('FE.parquet'); E.to_parquet('E.parquet'); print(FE.shape, FE.mean().round(2).to_string())
