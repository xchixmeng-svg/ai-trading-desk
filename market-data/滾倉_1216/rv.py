from ra import *
import ra,load,concurrent.futures as cf,os
X=[(i,t) for i,t in enumerate(T) if t['st'] in('A_up','B')]
ms=sorted({m for _,t in X for m in load.months(str(pd.to_datetime(t['t'],unit='ms'))[:7],str(pd.to_datetime(t['xt'],unit='ms'))[:7])})
need={}
for i,t in X:
    for m in load.months(str(pd.to_datetime(t['t'],unit='ms'))[:7],str(pd.to_datetime(t['xt'],unit='ms'))[:7]):need.setdefault(m,set()).add(t['s'])
D={}
for m in ms:
    k=load.load('klines_5m',m,m,symbols=sorted(need[m]),columns=['symbol','open_time','open','high','low','close'])
    for s,g in k.groupby('symbol'):D.setdefault(s,[]).append(g[['open_time','open','high','low','close']].to_numpy(float))
    p=os.path.join('cache',f'm-{m}','klines_5m.parquet')
    if os.path.exists(p):os.remove(p)
D={s:(lambda a:a[np.argsort(a[:,0])])(np.concatenate(v)) for s,v in D.items()}
T5={};bad=0
for i,t in X:
    b=D[t['s']];a=np.searchsorted(b[:,0],t['t']);z=np.searchsorted(b[:,0],t['xt']);q=b[a:z]
    # cut at the bar where the recorded exit price is first hit inside the last hour
    if len(q)==0:bad+=1;continue
    w=np.flatnonzero((q[:,0]>=t['xt']-H)&(q[:,3]<=t['px']*1.001)&(q[:,2]>=t['px']*.999))
    if len(w) and t['xt']-t['t']<720*H-H:q=q[:w[0]+1]
    T5[i]=dict(t,bars=q)
print(len(T5),bad)
import pickle;pickle.dump(T5,open('T5.pkl','wb'))
P=[('全期',0,9e15),('20-23',0,ts('2024-01-01')),('24-26',ts('2024-01-01'),9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
def get5(i,c):
    if ('5',i,c) not in RT:
        t=T[i];RT[('5',i,c)]=(t['R'],[],t['xt']) if c is None else roll(T5.get(i,t),c[2],c[1],c[3],c[0])
    return RT[('5',i,c)]
g1=ra.get
def show(n,cfg,f):
    ra.get=f;print(n,' | '.join(f"{q} {r[0]:,.0f}/{r[1]:.0%}{'停' if r[4] else ''}" for q,a,z in P for r in [acct(cfg,a,z)]),flush=True)
show('現在',{},g1)
for cfg in([('B',('own',.5,1.,1))],[('B',('own',1.,1.,1))],[('B',('own',.5,1.5,1))],[('B',('own',.5,2.,1))],[('B',('own',.25,1.,1))],[('B',('all',.5,1.,1))],[('B',('all',1.,.25,1))],[('B',('all',1.,.5,1))],[('A_up',('own',.25,.25,1))],[('A_up',('own',.5,1.,1))],[('A_up',('own',.5,2.,1))],[('A_up',('own','float',1.,4))],[('B',('own',.5,1.,1)),('A_up',('own',.25,.25,1))]):
    for n,f in(('1h',g1),('5m',get5)):show(f'{n} {cfg}',dict(cfg),f)
for st in('A_up','B'):
    for c in(('own',.5,1.,1),('own',1.,1.,1)):
        v=[(T[i]['t'],addR(T5[i],roll(T5[i],c[2],c[1],c[3],c[0])[1]),len(roll(T5[i],c[2],c[1],c[3],c[0])[1])) for i in T5 if T[i]['st']==st]
        v=np.array(v);u=v[v[:,2]>0];print(st,c,'加碼次數',len(u),'賺',(u[:,1]>0).sum(),'合計R',u[:,1].sum().round(1),'拿掉最好3次',np.sort(u[:,1])[:-3].sum().round(1),'前',u[u[:,0]<SP,1].sum().round(1),'後',u[u[:,0]>=SP,1].sum().round(1))
