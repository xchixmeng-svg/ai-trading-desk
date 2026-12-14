import json
exec(open('/home/claude/work/replay.py').read().split("if __name__")[0])
import pickle
R={}
def go(lab,**kw):
    A,out,ch,eq=run(**kw); R[lab]=(A,out,ch,eq)
    n=out.st.value_counts().to_dict()
    mt=[c for c in ch]; ends=pd.Series([c['end'] for c in mt]).value_counts().to_dict()
    print(f"{lab}: {A.cash:,.0f}U 回落{A.mdd*100:.0f}% | 馬丁{len(mt)}串 {ends} | 耗盡空{n.get('EXH',0)}筆",flush=True)
go('現行(去BS)無暴漲',mode='research',fixed=True,pump=False)
go('研究事件+舊馬丁',mode='research',fixed=False)
go('研究事件+修正馬丁',mode='research',fixed=True)
go('線上事件+修正馬丁',mode='live',fixed=True)
pickle.dump({k:(v[1],v[2],v[3]) for k,v in R.items()},open('runs.pkl','wb'))
