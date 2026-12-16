import rk,pickle
from rk import *
T5=pickle.load(open('T5b.pkl','rb'))
def get5(i,c):
    if (i,c) not in RT:
        t=T[i];RT[(i,c)]=(t['R'],[],t['xt']) if c is None else roll(T5.get(i,t),c[2],c[1],c[3],c[0])
    return RT[(i,c)]
rk.get=get5
u=('own',.5,1.,1)
C={'不滾':{},'突破加一次50%':{'A_up':u,'B':u},'805萬那組':{'A_up':('own','float',1.5,4),'B':('all',2.,.75,4),'DIP':u},'1274萬那組':{'A_up':('own','float',.75,4),'B':('own',2.,.5,4),'DIP':('own',2.,.5,4)},'全部浮盈全滾':{s:('own','float',1.,4) for s in PCT}}
P=[('全期',0,9e15),('24-26',ts('2024-01-01'),9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
starts=[ts(f'{y}-{m:02d}-01') for y in range(2021,2026) for m in range(1,13)]+[ts(f'2026-{m:02d}-01') for m in range(1,5)]
for kl in(.6,99):
    rk.KL=kl;print('=== 停機線',kl)
    for n,c in C.items():
        q=[acct(c,a,z) for _,a,z in P];print(n,' '.join(f"{p[0]} {x[0]:,.0f}/{x[1]:.0%}{'停' if x[4] else ''}" for p,x in zip(P,q)),flush=True)
        w=[acct(c,a,min(a+int(365*86400000),ts('2026-11-01'))) for a in starts];f=np.array([x[0] for x in w]);d=np.array([x[1] for x in w]);print('   任一月開始做一年: 中位',round(np.median(f)),'最差',round(f.min()),'虧錢比例',round((f<500).mean(),2),'剩不到一半',round((f<250).mean(),2),'回撤>60%',round((d>=.6).mean(),2),'>80%',round((d>=.8).mean(),2),'>=100%',round((d>=1).mean(),2))
