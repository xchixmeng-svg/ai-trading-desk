import rf
from rf import *
u=('own',.5,1.,1)
C={'S0':{},'S1':{'A_up':u,'B':u},'S2':{'A_up':('own','float',1.5,4),'B':('all',2.,.75,4),'DIP':u}}
P=[('全期',0,9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
Z=ts('2026-11-01');ST=[s for s in (ts(f'{y}-{m:02d}-01') for y in range(2021,2026) for m in range(1,13)) if s+365*86400000<=Z]
def run(tag,kl,cost=1.,rm=1.):
    rf.KL=kl;rf.COST=cost;rf.RM=rm;W={}
    print('##',tag)
    for n,c in C.items():
        q=[acct(c,a,z) for _,a,z in P];w=[acct(c,a,a+365*86400000) for a in ST];f=np.array([x[0] for x in w]);W[n]=f;d=np.array([x[1] for x in w])
        print(n,' '.join(f"{p[0]} {x[0]:,.0f}/{x[1]:.1%}{'停' if x[4] else ''}" for p,x in zip(P,q)),'| 一年',len(f),'中位',round(np.median(f)),'最差',round(f.min()),'最深回撤',round(d.max(),3),'>60%',(d>=.6).sum(),flush=True)
    for n in('S1','S2'):r=W[n]/W['S0'];print('  ',n,'對S0配對 中位',round(np.median(r)-1,3),'贏的起點',(r>1).sum(),'/',len(r))
run('無停機線',99);run('60%停機',.6);run('成本加倍',99,2.);run('贏單7折',99,1.,.7)
rf.KL=99;rf.COST=rf.RM=1.
for k in(1.1,1.2,1.3):x=acct({},0,9e15,{'A_up':k,'B':k});print('不滾 本金x',k,f'{x[0]:,.0f}/{x[1]:.1%}')
