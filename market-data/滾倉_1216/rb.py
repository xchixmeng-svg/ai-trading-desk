from ra import *
P=[('全期',0,9e15),('20-23',0,ts('2024-01-01')),('24-26',ts('2024-01-01'),9e15)]
Y=[(y,ts(f'{y}-01-01'),ts(f'{y+1}-01-01')) for y in range(2021,2027)]
def row(cfg,scale=None):return [acct(cfg,a,z,scale)[:2]+(acct(cfg,a,z,scale)[4],) for q,a,z in P]
fm=lambda r:' | '.join(f"{x[0]:,.0f}/{x[1]:.0%}{'停' if x[2] else ''}" for x in r)
b=row({});print('base',fm(b))
keep=[]
for s in('A_up','B','DIP','BS','LH','FL','EXH'):
    L=[]
    for st in('own','all'):
        for a in(.25,.5,1.,'float'):
            for g in(.25,.5,1.,1.5,2.,3.):
                for m in(1,2,4):
                    if st=='all' and m==1 and 0:continue
                    r=row({s:(st,a,g,m)});L.append(((st,a,g,m),r))
    up=[x for x in L if x[1][1][0]>b[1][0] and x[1][2][0]>b[2][0]];dd=[x for x in up if x[1][0][1]<=b[0][1]+.02 and x[1][2][1]<=b[2][1]+.02 and x[1][1][1]<=b[1][1]+.02]
    print(f"== {s}: {len(L)}種 前後段都變多 {len(up)}，而且回撤沒變大 {len(dd)} | 全期變少 {sum(x[1][0][0]<b[0][0] for x in L)} 停機/爆 {sum(x[1][0][2] for x in L)}")
    med=np.median([x[1][0][0] for x in L]);print('   median full',f'{med:,.0f}')
    for c,r in sorted(L,key=lambda x:-x[1][1][0])[:2]:print('   前段最好',c,fm(r))
    for c,r in sorted(dd,key=lambda x:-min(x[1][1][0]/b[1][0],x[1][2][0]/b[2][0]))[:4]:print('   穩',c,fm(r));keep.append((s,c))
print('== 只加大本金比例')
for s in('A_up','B'):
    for k in(1.25,1.5,2):print(s,k,fm(row({},{s:k})))
import pickle;pickle.dump(keep,open('keep.pkl','wb'))
