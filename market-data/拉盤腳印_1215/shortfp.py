exec(open('feat.py').read().split("start=(int")[0])
D=pd.read_parquet('feat.parquet').replace([np.inf,-np.inf],np.nan)
qt={f:D[f].quantile(q) for f,q in (('oi72',.8),('vol',.8),('ls72',.3))}
def fp(i,j):
    if i<720 or np.isnan(OI[i,j]) or np.isnan(OI[i-72,j]): return None
    px72=C[i,j]/C[i-72,j]-1; oi72=OI[i,j]/OI[i-72,j]-1; vol=q24[i,j]/(q7[i,j]/7); ls72=LS[i,j]/LS[i-72,j]-1; fu=F[i,j]
    c=dict(漲=px72>0.10,持倉增=oi72>qt['oi72'],量大=vol>qt['vol'],散戶轉空=ls72<qt['ls72'],費率負=fu<0)
    return c
t=pd.read_csv('/home/claude/atd-pub/market-data/加碼重跑_1207/v13加三策略_逐筆.csv')
rows=[]
for r in t.itertuples():
    j=J.get(r.symbol); 
    if j is None: continue
    i=int((r.entry_t-T0)//H)-1          # last closed hour before entry
    a=i+1; b=int((r.exit_t-T0)//H)-1; g=C[b,j]/O[a,j]-1
    side=1 if abs(g-(r.R*r.d+0.004))<abs(-g-(r.R*r.d+0.004)) else -1
    if side>0: continue
    c=fp(i,j)
    if c is None: continue
    rows.append(dict(st=r.strategy,sym=r.symbol,t=pd.to_datetime(r.entry_t,unit='ms'),R=r.R,**c))
x=pd.read_csv('/home/claude/atd-pub/market-data/暴漲做空_1214/線上事件_修正馬丁_帳戶逐筆.csv'); x=x[x.st=='EXH']
for r in x.itertuples():
    j=J[r.sym]; i=int((r.t_in-T0)//H)-1; c=fp(i,j)
    if c is None: continue
    rows.append(dict(st='EXH',sym=r.sym,t=pd.to_datetime(r.t_in,unit='ms'),R=r.pnl/r.risk,**c))
Z=pd.DataFrame(rows); ks=['漲','持倉增','量大','散戶轉空','費率負']
Z['分數']=Z[ks].sum(1); Z['全腳印']=Z[ks].all(1); Z['無漲腳印']=Z[['持倉增','量大','散戶轉空','費率負']].all(1)
Z.to_pickle('shortfp.pkl')
nm={'LH':'空弱勢反彈','BS':'跌破做空','B':'突破B做空','A':'突破A做空','A_up':'強突破做空','EXH':'耗盡空'}
for st,g in Z.groupby('st'):
    print(f'== {nm.get(st,st)} {len(g)}筆 平均{g.R.mean():+.2f}R')
    print(g.groupby('分數').R.agg(筆數='size',勝率=lambda v:(v>0).mean(),平均R='mean',合計R='sum').round(2).to_string())
    for k in ks: 
        a,b=g[g[k]].R,g[~g[k]].R
        print(f'   {k}: 有 {len(a)}筆 {a.mean():+.2f}R | 沒有 {len(b)}筆 {b.mean():+.2f}R')
