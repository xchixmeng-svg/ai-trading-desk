import pickle,numpy as np,pandas as pd,collections
T=pickle.load(open('T.pkl','rb'));SL=.001;CO=.004
def roll(t,g,size,mx,stop):
    """size: float a = each add a x base; 'float' = add (floating profit x leverage). stop: 'own' each add has its own stop one step back, base
    unchanged; 'all' whole position out at one step back of the latest add. Returns base pnl R, list of adds (t,ratio,exit_t,pnlR)"""
    e,d,s,b=t['e'],t['d'],t['side'],t['bars'];A=[];k=1;n=len(b);st=None
    for i in range(n):
        o,h,l,c=b[i,1:5];last=i==n-1
        # stops first
        if stop=='own':
            for a in A:
                if a['x'] is None and s*((l if s>0 else h)-a['sl'])<=0 and a['i']<i:
                    a['x']=(min(o,a['sl']) if s>0 else max(o,a['sl']))*(1-s*SL);a['xt']=b[i,0]
        elif st is not None and s*((l if s>0 else h)-st)<=0:
            px=(min(o,st) if s>0 else max(o,st))*(1-s*SL)
            for a in A:a['x']=px;a['xt']=b[i,0]
            base=(s*(px/e-1)-CO)/d;return base,A,b[i,0]
        while k<=mx:
            lv=e*(1+s*k*g*d)
            if s*((h if s>0 else l)-lv)<0:break
            p=(max(o,lv) if s>0 else min(o,lv))*(1+s*SL)
            if size=='float':
                fl=(s*(p/e-1)-CO)+sum(a['r']*s*(p/a['p']-1) for a in A if a['x'] is None);r=max(0,fl*t['lev'])
            else:r=size
            sl=e*(1+s*(k-1)*g*d)
            A.append(dict(p=p,r=r,sl=sl,i=i,t=b[i,0],x=None,xt=None))
            if stop=='all':st=sl
            # same bar closed beyond the stop after the add -> stopped
            if s*(c-sl)<=0 and not last:
                px=sl*(1-s*SL)
                if stop=='own':A[-1].update(x=px,xt=b[i,0])
                else:
                    for a in A:a['x']=px;a['xt']=b[i,0]
                    return (s*(px/e-1)-CO)/d,A,b[i,0]
            k+=1
    for a in A:
        if a['x'] is None:a['x']=t['px'];a['xt']=t['xt']
    return t['R'],A,t['xt']
def addR(t,A):return sum(a['r']*(t['side']*(a['x']-a['p'])/a['p']-CO*.75)*1 for a in A)/t['d']
SP=1704067200000
if __name__=='__main__':
    out=[]
    for st in('A_up','A','B','DIP','BS','LH','FL','EXH'):
        X=[t for t in T if t['st']==st]
        if st=='A':continue
        b1=sum(t['R'] for t in X if t['t']<SP);b2=sum(t['R'] for t in X if t['t']>=SP)
        print(f"== {st} n{len(X)} base 前{b1:+.1f} 後{b2:+.1f}");res=[]
        for stop in('own','all'):
            for size in(.5,1.,'float'):
                for g in(.5,1.,1.5,2.,3.):
                    for mx in(1,2,4):
                        v=[];
                        for t in X:
                            br,A,_=roll(t,g,size,mx,stop);v.append((t['t'],br+addR(t,A),len(A)))
                        v=np.array(v);f=v[:,0]<SP;res.append((stop,size,g,mx,v[f,1].sum(),v[~f,1].sum(),v[:,1].min(),v[:,1].max(),(v[:,2]>0).mean(),(v[:,1]<-1.5).sum()))
        q=pd.DataFrame(res,columns='stop size g mx pre post min max used bad'.split());q['both']=(q.pre>b1)&(q.post>b2);q['st']=st;q['d1']=q.pre-b1;q['d2']=q.post-b2;out.append(q)
        print('   better in both halves',q.both.sum(),'of',len(q),'| better pre',(q.d1>0).sum(),'post',(q.d2>0).sum())
        print(q.groupby(['stop','size'],sort=False)[['d1','d2']].mean().round(1).T.to_string())
        z=q.sort_values('pre',ascending=False).head(3);print(z[['stop','size','g','mx','pre','post','min','max','used']].round(2).to_string(index=False))
        print(q[q.both].assign(m=lambda z:np.minimum(z.d1,z.d2)).sort_values('m',ascending=False).head(5)[['stop','size','g','mx','pre','post','min','max','used']].round(2).to_string(index=False))
    pd.concat(out).to_pickle('rg.pkl')
