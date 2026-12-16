"""Replace the 66 breakout trades whose exit differs with their step-back (live rule) exit; 1h + 5m paths."""
exec(open('base.py').read().split("first=dict")[0])
import pickle,load,os
T=pickle.load(open('T.pkl','rb'));T5=pickle.load(open('T5b.pkl','rb'))
x=pd.read_csv('/home/claude/ai-trading-desk/market-data/加碼重跑_1207/放寬規則_有差的66筆.csv',encoding='utf-8-sig')
key={(r.strategy,r.symbol,r.entry_utc):r for r in x.itertuples(index=False)}
f=lambda t:str(pd.to_datetime(t,unit='ms'))[:16];hit=0;need={};J=[]
for i,t in enumerate(T):
    r=key.get((t['st'],t['s'],f(t['t'])))
    if r is None:continue
    hit+=1;b=B[t['s']];a=np.searchsorted(b[:,0],t['t']//H*H);xt=ts(r[8]);z=np.searchsorted(b[:,0],(xt-1)//H*H);R=float(r[5])
    T[i]=dict(t,R=R,xt=xt,px=t['e']*(1+t['side']*(R*t['d']+.004)),bars=b[a:z+1,:5].copy());J.append(i)
    for m in load.months(f(t['t'])[:7],f(xt)[:7]):need.setdefault(m,set()).add(t['s'])
print('replaced',hit)
D={}
for m in sorted(need):
    k=load.load('klines_5m',m,m,symbols=sorted(need[m]),columns=['symbol','open_time','open','high','low','close'])
    for s,g in k.groupby('symbol'):D.setdefault(s,[]).append(g[['open_time','open','high','low','close']].to_numpy(float))
    q=os.path.join('cache',f'm-{m}','klines_5m.parquet')
    if os.path.exists(q):os.remove(q)
D={s:(lambda a:a[np.argsort(a[:,0])])(np.concatenate(v)) for s,v in D.items()};ok=0
for i in J:
    t=T[i];b=D[t['s']];q=b[np.searchsorted(b[:,0],t['t']):np.searchsorted(b[:,0],t['xt'])]
    w=np.flatnonzero((q[:,0]>=t['xt']-H)&(q[:,3]<=t['px']*1.002)&(q[:,2]>=t['px']*.998))
    if len(w) and t['xt']-t['t']<719*H:q=q[:w[0]+1];ok+=1
    T5[i]=dict(t,bars=q)
print('exit price found',ok,'sumR A_up',sum(t['R'] for t in T if t['st']=='A_up'),'B',sum(t['R'] for t in T if t['st']=='B'))
pickle.dump((T,T5),open('TSB.pkl','wb'))
