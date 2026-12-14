exec(open('/home/claude/work/replay.py').read().split("if __name__")[0])
ts=lambda y:int(pd.Timestamp(f'{y}-01-01',tz='UTC').value//10**6)
rows=[]
for lab,kw in (('現行含BS(12/14研究的對照)',dict(mode='research',fixed=True,pump=False,keep_bs=True)),
               ('去BS',dict(mode='research',fixed=True,pump=False)),
               ('去BS+暴漲做空 研究事件 修正馬丁',dict(mode='research',fixed=True)),
               ('去BS+暴漲做空 研究事件 舊馬丁',dict(mode='research',fixed=False)),
               ('去BS+暴漲做空 線上事件 修正馬丁',dict(mode='live',fixed=True))):
    r={'版本':lab}
    for y in range(2021,2027):
        A,out,ch,eq=run(start=ts(y),end=ts(y+1),**kw); r[str(y)]=f'{A.cash:,.0f}U/{A.mdd*100:.0f}%'
    rows.append(r); print(r,flush=True)
pd.DataFrame(rows).to_csv('/home/claude/work/peryear.csv',index=False)
