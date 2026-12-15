import pandas as pd, numpy as np
H=3_600_000; T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
X=np.load('/home/claude/work/X.npy',mmap_mode='r'); O,Hh,L,C,Q=[np.asarray(X[k]) for k in range(5)]; N=C.shape[0]
SY=pd.read_csv('/home/claude/work/SY.csv').iloc[:,0].tolist()
D=pd.read_parquet('feat.parquet').replace([np.inf,-np.inf],np.nan)
p=lambda f,q: D[f].quantile(q)
W={'已啟動＋散戶轉空＋資金費負':(D.px72>0.10)&(D.oi72>p('oi72',.8))&(D.vol>p('vol',.8))&(D.ls72<p('ls72',.3))&(D.fund<0),
   '已啟動＋散戶轉空':(D.px72>0.10)&(D.oi72>p('oi72',.8))&(D.vol>p('vol',.8))&(D.ls72<p('ls72',.3)),
   '對照：沒有腳印（全部幣）':pd.Series(True,index=D.index)}
COST=0.003
def trade(j,k,exitm):
    e=O[k+1,j]; sl=L[k,j]*0.998; d=(e-sl)/e
    if not(e==e) or d<0.005 or d>0.15: return None
    best=e; stop=sl
    for m in range(k+1,min(N,k+1+exitm['hold'])):
        o,h,l,c=O[m,j],Hh[m,j],L[m,j],C[m,j]
        if h!=h: break
        if l<=stop: px=min(o,stop); return (px/e-1-COST)/d
        if exitm['tp'] and h>=e*(1+exitm['tp']*d): px=max(o,e*(1+exitm['tp']*d)); return (px/e-1-COST)/d
        best=max(best,h)
        if exitm['trail']:
            r=(best-e)/(e*d)
            if r>=exitm['trail'][0]: stop=max(stop,best-exitm['trail'][1]*e*d)
    c=C[min(N-1,k+exitm['hold']),j]
    return (c/e-1-COST)/d if c==c else None
EX={'目標3R/72h':dict(tp=3,trail=None,hold=72),'目標5R/72h':dict(tp=5,trail=None,hold=72),'目標10R/7天':dict(tp=10,trail=None,hold=168),
    '移動：漲2R後留2R/7天':dict(tp=None,trail=(2,2),hold=168),'移動：漲3R後留3R/7天':dict(tp=None,trail=(3,3),hold=168)}
for wl,mask in W.items():
    S=D[mask][['i','j']].sort_values('i').values
    if wl.startswith('對照'): S=S[::7]           # thin the control sample
    sig=[]; last={}
    for i,j in S:
        for k in range(i+1,min(N-2,i+25)):
            if C[k,j]!=C[k,j]: break
            if C[k,j]>np.nanmax(Hh[k-24:k,j]) and Q[k,j]>=2*np.nanmean(Q[k-24:k,j]):
                if j in last and k-last[j]<72: break
                last[j]=k; sig.append((j,k)); break
    print(f'== {wl}: 進場 {len(sig)} 筆',flush=True)
    for en,ex in EX.items():
        r=[(k,trade(j,k,ex)) for j,k in sig]; r=[(k,x) for k,x in r if x is not None]
        R=pd.Series([x for _,x in r]); yr=pd.Series([pd.Timestamp(T0+k*H,unit='ms').year for k,_ in r])
        hh=len(R)//2
        print(f'  {en}: 勝率{(R>0).mean():.0%} 平均{R.mean():+.2f}R 前半{R.iloc[:hh].mean():+.2f} 後半{R.iloc[hh:].mean():+.2f} 去最好5筆{R.sort_values().iloc[:-5].mean():+.2f} | 每年',
              {y:round(R[yr==y].mean(),2) for y in sorted(yr.unique())},flush=True)
