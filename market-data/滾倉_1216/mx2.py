from ra import *
import ra,pickle
T5=pickle.load(open('T5b.pkl','rb'))
def get5(i,c):
    if (i,c) not in RT:
        t=T[i];RT[(i,c)]=(t['R'],[],t['xt']) if c is None else roll(T5.get(i,t),c[2],c[1],c[3],c[0])
    return RT[(i,c)]
ra.get=get5
P=[('20-23',0,ts('2024-01-01')),('24-26',ts('2024-01-01'),9e15)]+[(str(y),ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
O=[None]+[(s,a,g,m) for s in('own','all') for a in(.5,1.,1.5,2.,'float') for g in(.5,.75,1.,1.5) for m in(1,2,4)]
def full(c):r=acct({k:v for k,v in c.items() if v});return r[0],r[1],r[4]
res=[]
one={}
for s in('A_up','B','DIP'):
    one[s]=sorted([(full({s:o}),o) for o in O],key=lambda x:-x[0][0]*(not x[0][2]))[:9]
    print(s,[(f'{x[0][0]:,.0f}',round(x[0][1],2),x[1]) for x in one[s][:3]],flush=True)
for _,a in one['A_up']+[(0,None)]:
    for _,b in one['B']+[(0,None)]:
        for d in (None,('own',.5,1.,1),one['DIP'][0][1]):
            c={'A_up':a,'B':b,'DIP':d};res.append((full(c),c))
n=len(res);ok=[x for x in res if not x[0][2]];print(n,'ok',len(ok))
ok.sort(key=lambda x:-x[0][0])

k=0
for r,c in ok:
    cc={k_:v for k_,v in c.items() if v};q=[];bad=False
    for _,a,z in P:
        x=acct(cc,a,z);q.append(x)
        if x[4]:bad=True;break
    if bad:continue
    k+=1;w=max([x[1] for x in q]+[r[1]])
    print(f'{r[0]:,.0f}/{r[1]:.0%} worst{w:.0%}',c,'|',' '.join(f"{p[0]} {x[0]:,.0f}/{x[1]:.0%}" for p,x in zip(P,q)),flush=True)
    if k>=12:break
