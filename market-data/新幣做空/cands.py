import numpy as np, pandas as pd
from core import SY,G,H
E=pd.read_parquet('E.parquet'); T=pd.read_parquet('T.parquet'); FE=pd.read_parquet('FE.parquet')
def build(fam,side,mode,cond,name):
    e=E[(E.fam==fam)&(E.side==side)]
    m=np.ones(len(e),bool)
    for c in cond: m&=FE.loc[e.index,c].to_numpy()
    e=e[m]
    t=T[(T['mode']==mode)&T.ev.isin(e.index)].join(E,on='ev')
    out=pd.DataFrame({'strategy':name,'symbol':[SY[j] for j in t.j],'entry_t':G[t.i+1],'exit_t':G[t.k]+H,'d':t.d,'R':t.R,
        'lev':np.clip((0.8/t.d).astype(int),1,10),'side':t.side})
    return out.sort_values('entry_t').reset_index(drop=True)
CANDS={
 'LS0':('LISTSHORT',-1,1,[]),
 'LSd':('LISTSHORT',-1,1,['btc_dir']),
 'LSr':('LISTSHORT',-1,1,['rel_0_10']),
 'DS':('DONCH20',-1,1,['oi_dn']),
 'TF':('TOPFADE',1,2,['h4_rsihot']),
}
if __name__=='__main__':
    import acct
    allc=[]
    for k,v in CANDS.items():
        c=build(*v,k); allc.append(c); print(k,len(c),c.R.mean().round(3))
    C=acct.prep(pd.concat(allc,ignore_index=True)); C.to_parquet('cand_trades.parquet')
