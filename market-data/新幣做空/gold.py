import numpy as np, pandas as pd
from load import load
M=60000; M15=900000; H=3600000; D=86400000
SW=int(pd.Timestamp('2025-12-11',tz='UTC').value//10**6)
g=pd.read_parquet('gold1m.parquet')
g=pd.concat([g[(g.symbol=='PAXGUSDT')&(g.open_time<SW)],g[(g.symbol=='XAUUSDT')&(g.open_time>=SW)]]).sort_values('open_time').drop_duplicates('open_time')
m1=g[['open_time','open','high','low','close']].to_numpy(float)
h=load('klines_1h','2024-01','2026-11',symbols=['PAXGUSDT','XAUUSDT'],columns=['symbol','open_time','close'])
h=pd.concat([h[(h.symbol=='PAXGUSDT')&(h.open_time<SW)],h[(h.symbol=='XAUUSDT')&(h.open_time>=SW)]]).sort_values('open_time').drop_duplicates('open_time')
def gold_open(ts):
    day=ts//D; wd=(day+3)%7; hh=(ts%D)//H
    if wd==5: return False
    if wd==6: return hh>=23
    if wd==4 and hh>=21: return False
    return hh!=21
# EMA sides at time
h1=h.open_time.to_numpy(); hc=h.close.to_numpy()
e200=pd.Series(hc).ewm(span=200,adjust=False).mean().to_numpy()
dd=h.assign(day=h.open_time//D).groupby('day').agg(c=('close','last'),n=('close','size'))
dday=dd.index.to_numpy(); dc=dd.c.to_numpy(); e100=pd.Series(dc).ewm(span=100,adjust=False).mean().to_numpy()
def trend(t):
    i=np.searchsorted(h1+H,t,side='right')-1   # last closed 1h
    k=np.searchsorted((dday+1)*D,t,side='right')-1
    if i<400 or k<60: return None
    a=np.sign(hc[i]-e200[i]); b=np.sign(dc[k]-e100[k])
    return int(a) if a==b and a!=0 else 0
# 15m bars
b=pd.DataFrame(m1,columns=['t','o','h','l','c']); b['k']=(b.t//M15)*M15
q=b.groupby('k').agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),n=('o','size')).reset_index()
q=q[q.n>=15].reset_index(drop=True)
T=q.k.to_numpy(); O,Hh,L,C=q.o.to_numpy(),q.h.to_numpy(),q.l.to_numpy(),q.c.to_numpy()
sig=[]; active=[]
for i in range(len(q)):
    ct=T[i]+M15
    active=[e for e in active if e['exp']>ct]
    hit=None
    for e in active:
        if (e['kind']=='bull' and C[i]<e['bottom']) or (e['kind']=='bear' and C[i]>e['top']): hit=e; break
    if hit is not None:
        active.remove(hit)
        if gold_open(T[i]) and gold_open(ct):
            side=-1 if hit['kind']=='bull' else 1
            leg=slice(hit['i0'],i+1)
            stop=Hh[leg].max() if side<0 else L[leg].min()
            sig.append((ct,side,C[i],stop))
    # new gaps from this bar (available after close)
    if i>=2 and T[i]-T[i-2]==2*M15 and gold_open(T[i]) and gold_open(T[i-2]):
        if L[i]>Hh[i-2] and (L[i]-Hh[i-2])/Hh[i-2]>=0.0006: active.append(dict(kind='bull',bottom=Hh[i-2],top=L[i],i0=i-2,exp=ct+10*M15))
        if Hh[i]<L[i-2] and (L[i-2]-Hh[i])/Hh[i]>=0.0006: active.append(dict(kind='bear',bottom=Hh[i],top=L[i-2],i0=i-2,exp=ct+10*M15))
mt=m1[:,0]
rows=[]; busy_until=0
for ct,side,e,stop in sig:
    if ct<int(pd.Timestamp('2025-06-01',tz='UTC').value//10**6): continue
    d=abs(stop-e)/e
    if d<0.004 or d>0.015: continue
    tr=trend(ct)
    if tr!=side: continue
    if ct<busy_until: continue   # max 1 open
    a=np.searchsorted(mt,ct)
    # limit rests 30 min: fill if touched
    fill=None
    for x in range(a,min(len(mt),a+30)):
        if mt[x]>=ct+30*M: break
        if (side>0 and m1[x,3]<=e) or (side<0 and m1[x,2]>=e): fill=x; break
    if fill is None: continue
    R1=e*d; sl=stop; best=e; tgt=e+side*3*R1; out=None
    for x in range(fill,len(mt)):
        t=mt[x]; o,hh,ll,c=m1[x,1:5]
        if x>fill or True:
            if side>0 and ll<=sl: out=(t,min(o,sl) if x>fill else sl,'stop'); break
            if side<0 and hh>=sl: out=(t,max(o,sl) if x>fill else sl,'stop'); break
        if (side>0 and hh>=tgt) or (side<0 and ll<=tgt): out=(t,tgt,'tp'); break
        best=max(best,hh) if side>0 else min(best,ll)
        mv=(best-e)*side/R1
        for trig,ns in ((1.0,1.0),(2.0,2.0)):
            if mv>=trig:
                nsl=e+side*ns*R1
                sl=max(sl,nsl) if side>0 else min(sl,nsl)
        if t+M-mt[fill]>=24*H or not gold_open(t+M): out=(t+M,c,'time'); break
    if out is None: continue
    xt,px,why=out
    fee=0.0002+(0.0006 if why!='tp' else 0.0002)
    ret=side*(px/e-1)-fee
    rows.append((mt[fill],xt+M if why!='time' else xt,side,e,stop,d,px,ret/d,why))
    busy_until=xt+M
G_=pd.DataFrame(rows,columns=['entry_t','exit_t','side','e','stop','d','px','R','why'])
G_['m']=pd.to_datetime(G_.entry_t,unit='ms').dt.to_period('M')
print(len(G_),'win',(G_.R>0).mean().round(2),'sumR',G_.R.sum().round(1)); print(G_.why.value_counts().to_dict())
print(G_.groupby('m').R.agg(['size','sum']).round(1).T.to_string())
G_.to_parquet('gold_trades.parquet')
