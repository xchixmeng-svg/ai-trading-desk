"""Ranking as the live worker (universe.top_by_volume): at each UTC 4h boundary t0, coins by the quote volume of the
1h bars that opened in [t0 - 720h, t0) (all closed by t0); a coin listed less than 30 days before t0 (first 1h bar
after t0 - 720h) is not ranked. Used for signals known in [t0, t0 + 4h). noncrypto.txt excluded."""
import os, sys, pickle, numpy as np, pandas as pd
os.chdir("/home/claude/xchixmeng-svg/ai-trading-desk/market-data"); sys.path.insert(0, ".")
from load import load
H = 3600_000; H4 = 4 * H
NC = set(open("noncrypto.txt").read().split())
k = load("klines_1h", "2020-07", "2026-10", columns=["symbol", "open_time", "quote_volume"])
k = k[~k.symbol.isin(NC)].drop_duplicates(["symbol", "open_time"])
first = k.groupby("symbol").open_time.min()
q = k.pivot(index="open_time", columns="symbol", values="quote_volume").fillna(0.0).sort_index(); del k
full = pd.RangeIndex(int(q.index.min()), int(q.index.max()) + H, H)
q = q.reindex(full, fill_value=0.0)
cs = q.cumsum()
RANK = {}
idx = q.index.to_numpy()
for t0 in range(int(idx[0] - idx[0] % H4 + H4), int(idx[-1]) + H + 1, H4):
    if t0 - 720 * H < idx[0]: continue
    hi = cs.loc[t0 - H] if t0 - H in cs.index else None
    lo = cs.loc[t0 - 721 * H] if t0 - 721 * H in cs.index else 0.0
    if hi is None: continue
    v = (hi - lo)
    v = v[(first.reindex(v.index) <= t0 - 720 * H) & (v > 0)].nlargest(100)
    RANK[t0] = {s: r for r, s in enumerate(v.index)}
pickle.dump(RANK, open("/home/claude/work/rank4.pkl", "wb"))
print("ok", len(RANK), pd.Timestamp(min(RANK), unit="ms"), pd.Timestamp(max(RANK), unit="ms"))
