exec(open('ign.py').read().split("COST=0.003")[0])
COST=0.003
def run1(j,k,e,sl,tp,trail,hold):
    d=(e-sl)/e
    if not(e==e) or d<0.005 or d>0.30: return None
    best=e; stop=sl
    for m in range(k,min(N,k+hold)):
        o,h,l,c=O[m,j],Hh[m,j],L[m,j],C[m,j]
        if h!=h: break
        if l<=stop: return (min(o,stop)/e-1-COST)/d
        if tp and h>=e*(1+tp*d): return (max(o,e*(1+tp*d))/e-1-COST)/d
        best=max(best,h)
        if trail and (best-e)/(e*d)>=trail: stop=max(stop,best-trail*e*d)
    c=C[min(N-1,k+hold-1),j]; return (c/e-1-COST)/d if c==c else None
m=W['已啟動＋散戶轉空＋資金費負']; strong=(D.px72>0.10)&(D.oi72>p('oi72',.95))&(D.vol>p('vol',.9))&(D.ls72<p('ls72',.15))&(D.fund<0)
for wl,mask in (('腳印',m),('腳印（更嚴：前5%）',strong)):
    S=D[mask][['i','j']].sort_values('i').values; last={}; ev=[]
    for i,j in S:
        if j in last and i-last[j]<72: continue
        last[j]=i; ev.append((i,j))
    print(f'== {wl}: {len(ev)} 次',flush=True)
    for lab,ent in (('立刻進場，停損放24h低點',lambda i,j:(i+1,O[i+1,j],np.nanmin(L[i-23:i+1,j])*0.998)),
                    ('立刻進場，停損放72h低點',lambda i,j:(i+1,O[i+1,j],np.nanmin(L[i-71:i+1,j])*0.998)),
                    ('等回檔：跌回前高附近才買，停損24h低點',None)):
        for tp,tr,hold in ((5,None,72),(10,None,168),(None,2,168),(None,3,168)):
            R=[];Y=[]
            for i,j in ev:
                if ent is None:
                    lvl=np.nanmax(Hh[i-71:i-23,j]); sl=np.nanmin(L[i-23:i+1,j])*0.998; got=None
                    for k in range(i+1,min(N-1,i+25)):
                        if L[k,j]<=lvl and lvl>sl: got=(k,min(O[k,j],lvl)); break
                    if not got: continue
                    k,e=got; x=run1(j,k,e,sl,tp,tr,hold)
                else:
                    k,e,sl=ent(i,j); x=run1(j,k,e,sl,tp,tr,hold)
                if x is not None: R.append(x); Y.append(pd.Timestamp(T0+i*H,unit='ms').year)
            R=pd.Series(R); Y=pd.Series(Y); hh=len(R)//2
            ex=f'目標{tp}R' if tp else f'移動留{tr}R'
            print(f'  {lab} | {ex}/{hold}h: {len(R)}筆 勝率{(R>0).mean():.0%} 平均{R.mean():+.2f}R 前半{R.iloc[:hh].mean():+.2f} 後半{R.iloc[hh:].mean():+.2f} 去最好5筆{R.sort_values().iloc[:-5].mean():+.2f} 正年{sum(R[Y==y].mean()>0 for y in Y.unique())}/{Y.nunique()}',flush=True)
