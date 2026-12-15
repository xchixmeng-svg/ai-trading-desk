exec(open('/home/claude/work/crash2.py').read().split("E=E.sort_values")[0])
def shortT(r,ret,stopr,hold):
    i,j=r.i,r.j; o,l,c=O[i,j],L[i,j],C[i,j]; lvl=c+ret*(o-c); stop=c+stopr*(o-c)
    for k in range(i+1,i+25):
        if Hh[k,j]!=Hh[k,j]: return None
        if Hh[k,j]>=lvl:
            e=max(O[k,j],lvl)
            if e>=stop: return None
            d=(stop-e)/e
            for m in range(k,min(N,k+hold)):
                oo,h,ll,cc=O[m,j],Hh[m,j],L[m,j],C[m,j]
                if h!=h: return dict(k=k,x=m,R=(-(C[m-1,j]/e-1)-COST)/d,d=d)
                if h>=stop: return dict(k=k,x=m+1,R=(-(max(oo,stop)/e-1)-COST)/d,d=d)
                if ll<=l: return dict(k=k,x=m+1,R=(-(min(oo,l)/e-1)-COST)/d,d=d)
            m=min(N-1,k+hold-1); return dict(k=k,x=m+1,R=(-(C[m,j]/e-1)-COST)/d,d=d)
    return None
iso=E[E.btc24>-0.02]
out={}
for lab,x in (('單幣崩全部',iso),('單幣崩＋幾乎沒下影',iso[iso.wick<=0.1])):
    rows=[]
    for r in x.itertuples():
        t=shortT(r,0.5,0.786,48)
        if t: rows.append(dict(strategy='CR',symbol=r.sym,entry_t=T0+t['k']*H,exit_t=T0+t['x']*H,d=t['d'],R=t['R'],lev=10,side=-1))
    out[lab]=pd.DataFrame(rows)
exec(open('/home/claude/work/replay.py').read().split("if __name__")[0])
ts=lambda y:int(pd.Timestamp(f'{y}-01-01',tz='UTC').value//10**6)
for lab,extra,pct_ in (('現行（含跌破做空）',None,None),)+tuple((f'＋{k} 每筆{p:.0%}',v,p) for k,v in out.items() for p in (0.01,0.02)):
    pc=None
    if pct_: 
        pc={'A': 0.0575, 'A_up': 0.10, 'B': 0.0225, 'DIP': 0.075, 'BS': 0.015, 'LH': 0.02, 'FL': 0.02, 'EXH': 0.02, 'MT': 0.01, 'GOLD':0.05,'CR':pct_}
    A,o,ch,eq=run('research',True,pump=False,keep_bs=True,extra=extra,pct=pc); ys=[]
    for y in range(2022,2027):
        a,*_=run('research',True,start=ts(y),end=ts(y+1),pump=False,keep_bs=True,extra=extra,pct=pc); ys.append(f'{y}:{a.cash:,.0f}/{a.mdd*100:.0f}%')
    n=int((o.st=='CR').sum()) if len(o) else 0
    print(f'{lab}: 全期 {A.cash:,.0f}U 回撤{A.mdd*100:.0f}% 崩跌空{n}筆 |',' '.join(ys),flush=True)
