import numpy as np, pandas as pd, itertools, sys
E=pd.read_parquet('E.parquet'); T=pd.read_parquet('T.parquet'); FE=pd.read_parquet('FE.parquet')
D=T.join(E[['fam','side','t']],on='ev')
D=D[(D.t>=pd.Timestamp('2020-09-01').value//10**6)&(D.t<pd.Timestamp('2026-11-01').value//10**6)]
yr=pd.to_datetime(D.t,unit='ms').dt.year.to_numpy()
cols=list(FE.columns); NF=len(cols)
def stats(mask,R,yr):
    pass
def search(sub,shuffle=False,rng=None):
    R=sub.R.to_numpy().copy(); y=yr[sub.index_pos]
    if shuffle: R=rng.permutation(R)
    Fm=FE.loc[sub.ev].to_numpy(bool)
    years=[2020,2021,2022,2023,2024,2025,2026]
    Y=np.stack([y==a for a in years],1)  # n x 7
    hA=y<=2023
    res=[]
    combos=[(a,) for a in range(NF)]+list(itertools.combinations(range(NF),2))
    # triples via pair masks x all
    def ev_masks(M):  # M: n x K bool
        cnt=Y.T.astype(np.float32)@M.astype(np.float32)      # 7 x K
        sm=(Y*R[:,None]).T.astype(np.float32)@M.astype(np.float32)
        return cnt,sm
    out=[]
    pair_masks=[]
    for a in range(NF):
        for b in range(a,NF):
            pm=Fm[:,a]&Fm[:,b]
            if pm.sum()<60: continue
            M=pm[:,None]&Fm[:,b:]  # triples a<=b<=c (c>=b); includes singles/pairs when c==b etc.
            cnt,sm=ev_masks(M)
            nA=cnt[:4].sum(0); nB=cnt[4:].sum(0); RA=sm[:4].sum(0)/np.maximum(nA,1); RB=sm[4:].sum(0)/np.maximum(nB,1)
            yrm=np.where(cnt>=10,sm/np.maximum(cnt,1),0)
            ok=(nA>=30)&(nB>=30)&(RA>=0.15)&(RB>=0.15)&(yrm.min(0)>=-0.05)
            for c in np.nonzero(ok)[0]:
                cc=tuple(sorted({a,b,b+c}))
                out.append((cc,int(nA[c]),float(RA[c]),int(nB[c]),float(RB[c]),*np.round(np.where(cnt[:,c]>0,sm[:,c]/np.maximum(cnt[:,c],1),np.nan),2)))
    df=pd.DataFrame(out,columns=['combo','nA','RA','nB','RB',*years]).drop_duplicates('combo') if out else pd.DataFrame()
    return df
rng=np.random.default_rng(0)
allres=[]
D=D.reset_index(drop=True); D['index_pos']=np.arange(len(D))
for (f,s,m),sub in D.groupby(['fam','side','mode']):
    r=search(sub)
    sh=[len(search(sub,True,rng)) for _ in range(3)]
    print(f,s,m,'n',len(sub),'pass',len(r),'shuffle',sh,flush=True)
    if len(r):
        r.insert(0,'grp',f'{f}|{s}|{m}'); r['shuf']=np.mean(sh); allres.append(r)
A=pd.concat(allres); A['combo']=A.combo.apply(lambda c:'+'.join(cols[x] for x in c)); A.to_parquet('combos.parquet')
