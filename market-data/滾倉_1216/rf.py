import pickle,numpy as np,pandas as pd,heapq,itertools,sys
from rg import roll,CO,addR,SP
T,T5=pickle.load(open('TSB.pkl','rb'))
STG=False;COST=1.;RM=1.;FIX=True
H=3600000;PCT={'A':.0575,'A_up':.10,'B':.0225,'DIP':.075,'BS':.015,'LH':.02,'FL':.02,'EXH':.02};MX={'DIP':3,'BS':10,'LH':10,'FL':5,'EXH':5};PR={'A':0,'A_up':0,'B':0,'DIP':0,'BS':1,'LH':2,'FL':3,'EXH':4}
ts=lambda s:int(pd.Timestamp(s,tz='UTC').timestamp()*1000)
RT={};KL=.6
def get(i,c):
    if (i,c) not in RT:
        t=T[i];RT[(i,c)]=(t['R'],[],t['xt']) if c is None else roll(T5.get(i,t),c[2],c[1],c[3],c[0])
    return RT[(i,c)]
def im(t,N):return 2*t['sig']*(N/max(t['v24'],1))**.5*N
def acct(cfg,a=0,z=9e15,scale=None,cash=500.,imp=True):
    scale=scale or {};ev=[]
    for i,t in enumerate(T):
        if a<=t['t']<z:heapq.heappush(ev,(t['t'],2,PR[t['st']],i,None))
    op={};peak=cash;mdd=0;eqs=[];last=None;n=0;adds=0;killed=False;worst=0
    def mark(h):
        u=0
        for i,p in op.items():
            t=T[i];k=int((h-t['bars'][0,0])//H)-1;
            if 0<=k<len(t['bars']):
                c=t['bars'][k,4];u+=p['N']*t['side']*(c/t['e']-1)+sum(x['N']*t['side']*(c/x['p']-1) for x in p['ad'] if x['on'])
        return cash+u
    while ev:
        tm,ty,_,i,k=heapq.heappop(ev)
        if op:
            h0=(last//H)
            for h in range(int(h0),int(tm//H)):
                e=mark(h*H);peak=max(peak,e);mdd=max(mdd,1-e/peak)
                if 1-e/peak>=KL:killed=True
        last=tm;t=T[i]
        if ty==2:
            if killed or len(op)>=30 or any(T[j]['s']==t['s'] for j in op):continue
            if t['st'] in MX and sum(T[j]['st']==t['st'] for j in op)>=MX[t['st']]:continue
            ddn=1-mark(int(tm//H)*H)/peak if STG else 0;rk=cash*PCT[t['st']]*scale.get(t['st'],1)*(.25 if ddn>=.5 else .5 if ddn>=.4 else 1);N=rk/t['d'];cap=.05*t['q']
            if cap>0 and N>cap:N=cap;rk=N*t['d']
            mg=sum(p['mg'] for p in op.values());ru=sum(p['rk'] for p in op.values())
            if mg+N/t['lev']>.68*cash or ru+rk>.40*cash:continue
            R,A,xt=get(i,cfg.get(t['st']));op[i]=dict(N=N,rk=rk,mg=N/t['lev'],ad=[dict(on=False,N=0,p=x['p']) for x in A],cap=cap);n+=1
            for k,x in enumerate(A):
                bl=300000 if i in T5 else H;heapq.heappush(ev,(min(x['t']+bl-2,xt-2),1,0,i,k));heapq.heappush(ev,(min(x['xt']+bl-1,xt-1),0,0,i,k))
            heapq.heappush(ev,(max(xt,t['t']+1),0,1,i,-1))
        elif ty==1:
            p=op.get(i)
            if not p or killed:continue
            x=get(i,cfg.get(t['st']))[1][k];w=x['r']*p['N'];w=min(w,max(0,(p['cap'] or 1e18)-p['N']-sum(y['N'] for y in p['ad'] if y['on'])))
            mg=sum(q['mg'] for q in op.values());w=min(w,max(0,.68*cash-mg)*t['lev'])
            ar=abs(x['p']-x['sl'])/x['p']+CO*.75;w=min(w,max(0,.40*cash-sum(q['rk'] for q in op.values()))/ar)
            if w>0:p['ad'][k].update(on=True,N=w);p['mg']+=w/t['lev'];p['rk']+=w*ar;p['ad'][k]['ar']=w*ar;adds+=1
        else:
            p=op.get(i)
            if not p:continue
            R,A,xt=get(i,cfg.get(t['st']))
            if k>=0:
                y=p['ad'][k]
                if y['on']:
                    x=A[k];cash+=y['N']*(t['side']*(x['x']/x['p']-1)-CO*.75*COST)-im(t,y['N']);p['mg']-=y['N']/t['lev'];y['on']=False;p['rk']-=y['ar']
            else:cash+=p['N']*(t['d']*R*(RM if R>0 else 1)-CO*(COST-1))-im(t,p['N']);del op[i]
            if not op:
                peak=max(peak,cash);mdd=max(mdd,1-cash/peak)
                if 1-cash/peak>=KL:killed=True
    return cash,mdd,n,adds,killed
if __name__=='__main__':
    P=[('全期',0,9e15),('2020-23',0,ts('2024-01-01')),('2024-26',ts('2024-01-01'),9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
    def show(n,cfg,scale=None):print(n,' | '.join(f"{q} {r[0]:,.0f}U/{r[1]:.0%}{'停' if r[4] else ''}" for q,a,z in P for r in [acct(cfg,a,z,scale)]),flush=True)
    show('現在',{})
    for g,a,m in((.5,1.,2),(.5,.5,2),(.5,.5,4),(1.,1.,1),(1.,.5,2),(1.,.5,4),(1.,1.,4),(2.,1.,2)):
        for st in('own','all'):
            c=(st,a,g,m);show(f'全部策略 {c}',{s:c for s in PCT})
    for c in(('own','float',1.,4),('all','float',1.,4),('all','float',2.,4)):show(f'全部策略 {c}',{s:c for s in PCT})
