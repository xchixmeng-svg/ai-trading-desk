import pandas as pd, numpy as np
A=pd.read_parquet('combos_all.parquet')
yA=['2020','2021','2022','2023']; A.columns=[str(c) for c in A.columns]
rows=[]
for g,s in A.groupby('grp'):
    selA=s[(s.RA>=0.2)&(s[yA].fillna(0).min(1)>=-0.05)]
    top=s.sort_values('RA',ascending=False).head(20)
    selB=s[(s.RB>=0.2)]
    rows.append(dict(grp=g,n=len(s),allRB=s.RB.mean().round(3),selA_n=len(selA),selA_RB=selA.RB.mean().round(3),selA_pos=(selA.RB>0).mean().round(2),
        top20A_RB=top.RB.mean().round(3),rho=s[['RA','RB']].corr('spearman').iloc[0,1].round(2),selB_RA=selB.RA.mean().round(3),allRA=s.RA.mean().round(3)))
print(pd.DataFrame(rows).to_string(index=False))
