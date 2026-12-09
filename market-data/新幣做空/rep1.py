import pandas as pd, numpy as np
E=pd.read_parquet('E.parquet'); T=pd.read_parquet('T.parquet')
D=T.join(E,on='ev'); D['yr']=pd.to_datetime(D.t,unit='ms').dt.year
D=D[(D.t>=pd.Timestamp('2020-09-01').value//10**6)]
D['half']=np.where(D.yr<=2023,'A','B')
def ex3(x): 
    s=np.sort(x.values); return s[:-3].mean() if len(s)>10 else np.nan
g=D.groupby(['fam','side','mode'])
out=pd.DataFrame({'n':g.size(),'R':g.R.mean().round(3),'ex3':g.R.apply(ex3).round(3)})
for h in 'AB':
    gg=D[D.half==h].groupby(['fam','side','mode']); out['n'+h]=gg.size(); out['R'+h]=gg.R.mean().round(3)
yr=D.groupby(['fam','side','mode','yr']).R.mean().unstack().round(2)
print(out.join(yr).to_string())
