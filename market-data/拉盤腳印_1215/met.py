import pandas as pd, numpy as np, subprocess, os, sys
B='https://github.com/xchixmeng-svg/ai-trading-desk/releases/download'
D='/home/claude/data/met/'
for m in pd.period_range('2021-12','2026-11',freq='M').strftime('%Y-%m'):
    out=D+f'h_{m}.parquet'
    if os.path.exists(out): continue
    for f in ('metrics_5m.parquet','funding.parquet','premium_1h.parquet'):
        subprocess.run(['curl','-sSL','-f','-o',D+'tmp_'+f,f'{B}/m-{m}/{f}'])
    x=pd.read_parquet(D+'tmp_metrics_5m.parquet')
    if x.ts.max()<10**12: x['ts']=x.ts*1000
    x['h']=x.ts//3_600_000*3_600_000
    x=x.sort_values('ts').groupby(['symbol','h']).last().reset_index()      # value at the end of each hour
    x=x[['symbol','h','sum_open_interest_value','count_long_short_ratio','sum_toptrader_long_short_ratio','sum_taker_long_short_vol_ratio']]
    x.to_parquet(out)
    fu=pd.read_parquet(D+'tmp_funding.parquet'); fu.to_parquet(D+f'f_{m}.parquet')
    pr=pd.read_parquet(D+'tmp_premium_1h.parquet',columns=['symbol','open_time','close']); pr.to_parquet(D+f'p_{m}.parquet')
    for f in ('metrics_5m.parquet','funding.parquet','premium_1h.parquet'): os.remove(D+'tmp_'+f)
    print(m,len(x),flush=True)
print('DONE')
