import sys,itertools,pickle,warnings;warnings.filterwarnings('ignore')
exec(open('base.py').read().split("first=dict")[0])
P='../xchixmeng-svg/ai-trading-desk/market-data/'
t=pd.read_csv(P+'加碼重跑_1207/v13加三策略_逐筆.csv',encoding='utf-8-sig')[['strategy','symbol','entry_t','exit_t','d','R','lev']]
bs=pd.read_csv(P+'拉盤腳印_1215/跌破做空_進場資金費_逐筆.csv',encoding='utf-8-sig')
x=pd.read_csv(P+'暴漲做空_1214/線上事件_修正馬丁_帳戶逐筆.csv',encoding='utf-8-sig');x=x[x.st=='EXH']
x=pd.DataFrame(dict(strategy='EXH',symbol=x.sym,entry_t=x.t_in,exit_t=x.t_out,d=x.risk/x.N,R=x.pnl/x.risk));x['lev']=[max(1,min(10,int(.8/d))) for d in x.d]
t=pd.concat([t,x],ignore_index=True)
T=[]
miss=0;err=[]
for r in t.itertuples():
    b=B.get(r.symbol)
    if b is None:miss+=1;continue
    i=np.searchsorted(b[:,0],r.entry_t//H*H);z=np.searchsorted(b[:,0],(r.exit_t-1)//H*H)
    if i>=len(b) or b[i,0]!=r.entry_t//H*H or z<i or z>=len(b):miss+=1;continue
    e=b[i,1];m=r.R*r.d+.004;fr=(r.entry_t%H)/H
    if fr>0 and r.strategy=='FL':
        fx=(r.exit_t%H)/H;pe=b[z,1]+(b[z,4]-b[z,1])*fx;e=pe/(1+m) if r.R>-.9 else b[i,1]+(b[i,4]-b[i,1])*fr;e=min(max(e,b[i,3]),b[i,2])
    g=b[z,4]/e-1
    s={'DIP':1,'FL':1,'BS':-1,'LH':-1,'EXH':-1}.get(r.strategy) or (1 if abs(g-m)<abs(-g-m) else -1)
    px=e*(1+s*m);ok=b[z,3]*.97<=px<=b[z,2]*1.03;err.append(ok)
    T.append(dict(st=r.strategy,s=r.symbol,t=int(r.entry_t),xt=int(r.exit_t),d=r.d,R=r.R,lev=r.lev,side=s,e=e,px=px,bars=b[i:z+1,:5].copy(),q=float(np.median(b[max(0,i-24):i,5])) if i else 0,ok=ok,sig=float(np.std(np.diff(np.log(b[max(0,i-169):i,4])))*24**.5) if i>20 else 0.,v24=float(b[max(0,i-24):i,5].sum())))
print('trades',len(T),'miss',miss,'exit px consistent',np.mean(err))
pickle.dump(T,open('T.pkl','wb'))
