from ra import *
import ra,load,concurrent.futures as cf,os
X=[(i,t) for i,t in enumerate(T) if t['st'] in('DIP','LH','A')]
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
import pickle;T5.update(pickle.load(open('T5.pkl','rb')));pickle.dump(T5,open('T5b.pkl','wb'))
P=[('全期',0,9e15),('20-23',0,ts('2024-01-01')),('24-26',ts('2024-01-01'),9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
def get5(i,c):
    if ('5',i,c) not in RT:
        t=T[i];RT[('5',i,c)]=(t['R'],[],t['xt']) if c is None else roll(T5.get(i,t),c[2],c[1],c[3],c[0])
    return RT[('5',i,c)]
g1=ra.get
def show(n,cfg,f):
    ra.get=f;print(n,' | '.join(f"{q} {r[0]:,.0f}/{r[1]:.0%}{'停' if r[4] else ''}" for q,a,z in P for r in [acct(cfg,a,z)]),flush=True)

show('現在',{},g1)
u=lambda a,g,m,s='own':(s,a,g,m)
for n,cfg in [(f'A強+B 加{int(a*100)}% @+{g}R x{m}',{'A_up':u(a,g,m),'B':u(a,g,m)}) for a,g,m in((.5,1.,1),(.5,.75,1),(.5,1.25,1),(.5,1.5,1),(.25,1.,1),(.75,1.,1),(1.,1.,1),(.5,1.,2),(.5,1.,4))]+[('A強 加50% @+1R x1',{'A_up':u(.5,1.,1)}),('A強+B 整筆一起走 加50%',{'A_up':u(.5,1.,1,'all'),'B':u(.5,1.,1,'all')}),('A強+B 浮盈全滾x4',{'A_up':u('float',1.,4),'B':u('float',1.,4)}),('A強+B 浮盈全滾 整筆停損x4',{'A_up':u('float',1.,4,'all'),'B':u('float',1.,4,'all')})]:show(n,cfg,get5)
for n,c in(('抄底 加50%@1R',u(.5,1.,1)),('抄底 加100%@1R',u(1.,1.,1)),('抄底 加50%@1R x4',u(.5,1.,4)),('抄底 加50%@2R',u(.5,2.,1)),('抄底 浮盈全滾x4',u('float',1.,4)),('抄底 浮盈全滾 整筆停損',u('float',1.,4,'all'))):show(n,{'DIP':c},get5)
for c in(u(.5,1.,1),u('float',1.,4)):
    v=[(T[i]['s'],round(T[i]['R'],1),round(addR(T5[i],roll(T5[i],c[2],c[1],c[3],c[0])[1]),1)) for i in T5 if T[i]['st']=='DIP' and roll(T5[i],c[2],c[1],c[3],c[0])[1]];print(c,sum(x[2] for x in v),sorted(v,key=lambda x:-abs(x[2]))[:9],sum(x[2]<0 for x in v),len(v))
allf={s:u('float',1.,4) for s in PCT};show('全部 浮盈全滾',allf,get5);show('全部 加50%@1R',{s:u(.5,1.,1) for s in PCT},get5)
for k in(1.1,1.2,1.3):
    ra.get=g1;print('只加大A強+B本金',k,' | '.join(f"{q} {r[0]:,.0f}/{r[1]:.0%}" for q,a_,z in P for r in [acct({},a_,z,{'A_up':k,'B':k})]))
ra.get=get5;r=acct({'A_up':u(.5,1.,1),'B':u(.5,1.,1)});print('n,adds',r[2:4])
