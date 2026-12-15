import numpy as np, pandas as pd
H=3_600_000; T0=int(pd.Timestamp('2020-08-01',tz='UTC').value//10**6)
X=np.load('/home/claude/work/X.npy',mmap_mode='r'); O,Hh,L,C,Q=[np.asarray(X[k]) for k in range(5)]; N=C.shape[0]
E=pd.read_pickle('crash_events.pkl').rename(columns={'drop':'dp'})
COST=0.005
def sim(j,k,e,stop,tp,side,hold):
    d=side*(e-stop)/e
    if not(e==e) or d<=0.005: return None
    for m in range(k,min(N,k+hold)):
        o,h,l,c=O[m,j],Hh[m,j],L[m,j],C[m,j]
        if h!=h: return (side*(C[m-1,j]/e-1)-COST)/d if m>k else None
        if (side>0 and l<=stop) or (side<0 and h>=stop):
            px=min(o,stop) if side>0 else max(o,stop); return (side*(px/e-1)-COST)/d
        if (side>0 and h>=tp) or (side<0 and l<=tp):
            px=max(o,tp) if side>0 else min(o,tp); return (side*(px/e-1)-COST)/d
    c=C[min(N-1,k+hold-1),j]; return (side*(c/e-1)-COST)/d if c==c else None
def longA(r,ret,hold,wait):
    i,j=r.i,r.j; o,l,c=O[i,j],L[i,j],C[i,j]
    k=i+1
    if wait:
        if L[i+1,j]<l: return None
        k=i+2
    e=O[k,j]; return sim(j,k,e,l*0.99,c+ret*(o-c),1,hold)
def shortA(r,ret,stopr,hold):
    i,j=r.i,r.j; o,l,c=O[i,j],L[i,j],C[i,j]; lvl=c+ret*(o-c); stop=c+stopr*(o-c)
    for k in range(i+1,i+25):
        if Hh[k,j]!=Hh[k,j]: return None
        if Hh[k,j]>=lvl:
            e=max(O[k,j],lvl)
            if e>=stop: return None
            return sim(j,k,e,stop,l,-1,hold) if Hh[k,j]<stop else (-(stop/e-1)-COST)/((stop-e)/e)
    return None
def show(lab,R,T):
    R=pd.Series(R,dtype=float); T=pd.Series(T); ok=R.notna(); R=R[ok]; T=T[ok]
    if len(R)<15: print(f'  {lab}: 樣本{len(R)}太少'); return
    y=T.dt.year; hh=len(R)//2; ys={k:round(v,2) for k,v in R.groupby(y.values).mean().items()}
    print(f'  {lab}: {len(R)}筆 勝率{(R>0).mean():.0%} 平均{R.mean():+.2f}R 前半{R.iloc[:hh].mean():+.2f} 後半{R.iloc[hh:].mean():+.2f} 去最好5筆{R.sort_values().iloc[:-5].mean():+.2f} | {ys}',flush=True)
E=E.sort_values('t')
F={'全部':E.index==E.index,'大盤一起崩(BTC24h跌>5%)':E.btc24<-0.05,'長下影':E.wick>0.3,'大盤崩或長下影':(E.btc24<-0.05)|(E.wick>0.3)}
print('== 做多（停損放崩跌最低點下1%）')
for fn,m in F.items():
    x=E[m]
    for ret,hold,wait in ((0.382,24,False),(0.5,24,False),(0.5,24,True),(0.5,72,True),(1.0,72,True)):
        show(f'{fn} | 目標反彈{ret:.0%} 抱{hold}h {"等下一根不破低" if wait else "收盤就買"}',[longA(r,ret,hold,wait) for r in x.itertuples()],x.t.values)
print('== 做空（只有單一個幣崩：BTC24h沒跌超過2%）：反彈到某個位置就空，目標回到崩跌最低點')
iso=E[E.btc24>-0.02]
for fn,m in (('單幣崩',iso.index==iso.index),('單幣崩＋幾乎沒下影',iso.wick<=0.1),('單幣崩＋資金費正',iso.fund>0)):
    x=iso[m]
    for ret,stopr,hold in ((0.382,0.786,48),(0.5,0.786,48),(0.382,1.0,72),(0.5,1.0,72),(0.236,0.618,48)):
        show(f'{fn} | 反彈{ret:.0%}空 停損{stopr:.0%} 抱{hold}h',[shortA(r,ret,stopr,hold) for r in x.itertuples()],x.t.values)

print('== 檢查：同一天很多幣一起崩')
x=E[(E.wick>0.3)].copy(); x['R']=[longA(r,1.0,72,True) for r in x.itertuples()]; x=x[x.R.notna()]
x['day']=x.t.dt.date
d=x.groupby('day').agg(n=('R','size'),R=('R','sum')).sort_values('n',ascending=False)
print('長下影做多：',len(x),'筆，分布在',len(d),'天；最多的幾天:'); print(d.head(6).round(2).to_string())
top=d.index[0]; y=x[x.day!=top]
print(f'拿掉 {top} 這一天後：{len(y)}筆 勝率{(y.R>0).mean():.0%} 平均{y.R.mean():+.2f}R；每天只算一筆（取平均）：{d[d.index!=top].R.div(d[d.index!=top].n).mean():+.2f}R，{(d.index!=top).sum()}天')
s=iso[iso.wick<=0.1].copy(); s['R']=[shortA(r,0.5,0.786,48) for r in s.itertuples()]; s=s[s.R.notna()]; s['day']=s.t.dt.date
ds=s.groupby('day').agg(n=('R','size'),R=('R','mean'))
print(f'單幣崩空單：{len(s)}筆 分布在{len(ds)}天，最多一天{ds.n.max()}筆；每天平均{ds.R.mean():+.2f}R')
