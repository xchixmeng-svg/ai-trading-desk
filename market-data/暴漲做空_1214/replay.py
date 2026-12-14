"""現行帳戶重跑（12/14 晚，修正版馬丁）。

一個 500U 帳戶，每小時一步：
  * 原有策略：加碼重跑_1207/v13加三策略_逐筆.csv 的逐筆結果（R 已含成本），跌破做空 BS 停用所以拿掉
  * 耗盡空 EXH：照 atd/trading_core/pumpshort.exh_signal，1 小時訊號、下一根開盤進場，5 分 K 判斷停損/目標（同根先算停損）
  * 3 手馬丁 MART：照線上 MartTrader，5 分 K 逐根走，每一手都用「當下帳戶現金」算大小、過帳戶上限（5% 成交量、
    保證金 68%、停損總和 40%、30 筆、最多 3 串），擋掉就整串結束
      fixed=True  第 2、3 手出場價照實際成交數量算；下一手停損只用已收盤的 K（+ 停損那根 5 分 K 的開盤）
      fixed=False 舊程式：出場價照想要的 2 倍/4 倍算；停損讀整根還沒收完的小時 K
用法：python3 replay.py <events: live|research> <fixed: 1|0> [start YYYY-MM-DD] [end YYYY-MM-DD]
"""
import sys, json, numpy as np, pandas as pd

H, M5 = 3_600_000, 300_000
T0 = int(pd.Timestamp('2020-08-01', tz='UTC').value // 10**6)
W = '/home/claude/work/'
X = np.load(W + 'X.npy', mmap_mode='r'); O, Hh, L, C, Q = [np.asarray(X[k]) for k in range(5)]
SY = pd.read_csv(W + 'SY.csv').iloc[:, 0].tolist(); J = {s: i for i, s in enumerate(SY)}
NB = C.shape[0]
COST = 0.004
CAP_FRAC = 0.05


def bi(t): return int((t - T0) // H)


# ---------- 5m bars of the event windows
M = pd.read_parquet(W + 'm5_events.parquet')
M5D = {s: (g.open_time.to_numpy(np.int64), g[['open', 'high', 'low', 'close']].to_numpy(np.float64))
       for s, g in M.groupby('symbol')}


def m5(sym, a, b):
    """5m bars with a <= open_time < b."""
    t, x = M5D[sym]
    i, k = np.searchsorted(t, a), np.searchsorted(t, b)
    return t[i:k], x[i:k]


def volcap(j, i):
    """5 % of the median quote volume of the 24 closed 1h bars before bar i."""
    q = Q[max(0, i - 24):i, j]; q = q[~np.isnan(q)]
    return CAP_FRAC * float(np.median(q)) if len(q) else None


def sig24(j, i):
    c = C[max(0, i - 169):i, j]; c = c[~np.isnan(c)]
    return float(np.std(np.diff(np.log(c))) * np.sqrt(24)) if len(c) > 20 else np.nan


def v24(j, i):
    return float(np.nansum(Q[max(0, i - 24):i, j]))


def impact(N, j, i):
    s, v = sig24(j, i), v24(j, i)
    return 2 * s * np.sqrt(N / max(v, 1)) * N if v > 0 and s == s else 0.0


def lev_of(d, cap=10): return max(1, min(cap, int(0.8 / d))) if d > 0 else 1


# ---------- signals
def contig(j, a, b): return not np.isnan(C[a:b, j]).any()


def mart_leg1(ev):
    i, j = ev.i, ev.j
    if i < 24 or not contig(j, i - 24, i + 1): return None
    for k in range(i + 1, min(NB, i + 25)):
        if np.isnan(C[k, j]) or np.isnan(L[k - 1, j]): return None
        if C[k, j] < L[k - 1, j]:
            stop = np.nanmax(Hh[i - 23:k + 1, j]) * 1.01
            tgt = C[i, j] - (C[i, j] - C[i - 24, j]) * 0.5
            return dict(sig_bar=k, t_in=T0 + (k + 1) * H, stop=stop, target=tgt)
    return None


def exh(ev, drop=0.2, reb=0.5, k=4, win=168):
    i, j = ev.i, ev.j
    if i < 23: return None
    P, pk, low, dropped = np.nanmax(Hh[i - 23:i + 1, j]), i, np.inf, False
    for m in range(i + 1, min(NB, i + win)):
        if np.isnan(C[m, j]): return None
        h = Hh[m, j]
        if h > P:
            P, pk, low, dropped = h, m, np.inf, False; continue
        low = min(low, L[m, j])
        if not dropped and low <= P * (1 - drop): dropped = True
        if dropped and m - k > pk:
            c = m - k; hc = Hh[c, j]
            if hc == np.nanmax(Hh[c - k:m + 1, j]) and hc < P and hc - low >= reb * (P - low) and hc >= low:
                return dict(sig_bar=m, t_in=T0 + (m + 1) * H, stop=np.nanmax(Hh[c:m + 1, j]) * 1.01)
    return None


def exh_trade(sym, s):
    """Run one 耗盡空 on 5m bars; returns entry, exit_t, R (net of COST), d."""
    t, x = m5(sym, s['t_in'], s['t_in'] + 168 * H)
    if len(t) == 0: return None
    e = x[0, 0]; stop = s['stop']; d = (stop - e) / e
    if d <= 0.003 or d > 0.35: return dict(skip='STOP_RANGE')
    tp = e - 2 * (stop - e)
    for k in range(len(t)):
        o, h, l, c = x[k]
        if h >= stop: px = max(o, stop); return dict(e=e, d=d, exit_t=int(t[k]) + M5, R=((e - px) / e - COST) / d, why='STOP')
        if l < tp: px = min(o, tp); return dict(e=e, d=d, exit_t=int(t[k]) + M5, R=((e - px) / e - COST) / d, why='TARGET')
    px = x[-1, 3]
    return dict(e=e, d=d, exit_t=int(t[-1]) + M5, R=((e - px) / e - COST) / d, why='TIME')


# ---------- account
class Acct:
    def __init__(s, cash=500.0):
        s.cash, s.peak, s.mdd, s.killed = cash, cash, 0.0, False
        s.open = []          # dict(sym, st, N, risk, mg, j, e, side, exit_t, pnl)
        s.log = []

    def margin(s): return sum(p['mg'] for p in s.open)
    def riskused(s): return sum(p['risk'] for p in s.open if p['st'] != 'GOLD')
    def held(s, sym): return any(p['sym'] == sym for p in s.open)

    def can(s, st, N, d, lev, maxc=None):
        if s.killed: return 'KILL'
        if len(s.open) >= 30: return 'MAX_OPEN'
        if maxc and sum(p['st'] == st for p in s.open) >= maxc: return 'MAX_STRAT'
        if s.margin() + N / lev > 0.68 * s.cash: return 'MARGIN_CAP'
        if s.riskused() + N * d > 0.40 * s.cash: return 'RISK_CAP'
        return ''


def run(mode, fixed, start=None, end=None, pct=None, keep_bs=False, pump=True):
    pct = pct or {'A': 0.0575, 'A_up': 0.10, 'B': 0.0225, 'DIP': 0.075, 'BS': 0.015, 'LH': 0.02, 'FL': 0.02, 'EXH': 0.02, 'MT': 0.01}
    maxc = {'DIP': 3, 'BS': 10, 'LH': 10, 'FL': 5, 'EXH': 5}
    base = pd.read_csv('/home/claude/atd-pub/market-data/加碼重跑_1207/v13加三策略_逐筆.csv')
    if not keep_bs: base = base[base.strategy != 'BS']
    base = base[['strategy', 'symbol', 'entry_t', 'exit_t', 'd', 'R', 'lev']].copy()
    sides = []
    for r in base.itertuples():      # same side inference as market-data/新幣做空/acct.py
        j = J.get(r.symbol, -1); a = bi(r.entry_t); b = bi(r.exit_t) - 1
        g = C[b, j] / O[a, j] - 1 if j >= 0 else 0
        sides.append(1 if abs(g - (r.R * r.d + 0.004)) < abs(-g - (r.R * r.d + 0.004)) else -1)
    base['side'] = sides
    E = pd.read_pickle(W + f'events_{mode}.pkl')
    rows = []
    for ev in (E.itertuples() if pump else []):
        s = mart_leg1(ev)
        if s: rows.append(dict(kind='MT', sym=ev.symbol, j=ev.j, t=s['t_in'], ev=ev, s=s))
        x = exh(ev)
        if x: rows.append(dict(kind='EXH', sym=ev.symbol, j=ev.j, t=x['t_in'], ev=ev, s=x))
    cand = [dict(kind='BASE', sym=r.symbol, j=J.get(r.symbol, -1), t=int(r.entry_t), r=r) for r in base.itertuples()] + rows
    if start: cand = [c for c in cand if c['t'] >= start]
    if end: cand = [c for c in cand if c['t'] < end]
    pr = {'BASE': 0, 'MT': 1, 'EXH': 2}     # other accounts first, then the pump scan (馬丁 before 耗盡空)
    cand.sort(key=lambda c: (c['t'], pr[c['kind']], c['sym']))
    A = Acct(); chains = []; out = []; eq = []
    h0 = bi(min(c['t'] for c in cand)); h1 = bi(max(c['t'] for c in cand)) + 24 * 9
    ci = 0

    def close(p, pnl, t, why, extra=None):
        A.cash += pnl; A.open.remove(p)
        out.append(dict(st=p['st'], sym=p['sym'], t_in=p['t_in'], t_out=t, N=round(p['N'], 2), risk=round(p['risk'], 4),
                        pnl=round(pnl, 4), cash=round(A.cash, 2), why=why, **(extra or {})))

    def open_pos(st, sym, j, t, e, side, N, d, lev, exit_t=None, R=None):
        p = dict(st=st, sym=sym, j=j, t_in=t, e=e, side=side, N=N, risk=N * d, mg=N / lev, exit_t=exit_t, R=R)
        A.open.append(p); return p

    def mart_leg(c, leg, e, stop, t, h):
        """Open leg 2/3 at price e (after the previous leg's stop). Returns position or None (chain ends)."""
        side = 1 if leg == 2 else -1
        d = side * (e - stop) / e
        if d <= 0.002: return None, 'STOP_WRONG_SIDE'
        if d > 0.35: return None, 'STOP_TOO_WIDE'
        if c['until'] - t <= 0.5 * H: return None, 'CHAIN_TIME_UP'
        want = c['n1'] * 2 ** (leg - 1)
        cap = volcap(c['j'], h)
        if cap is None: return None, 'VOLUME_UNAVAILABLE'
        N = min(want, cap)
        lev = lev_of(d)
        why = A.can('MT', N, d, lev)
        if why: return None, why
        notional_for_target = N if fixed else want
        need = (c['goal'] - c['realized']) / notional_for_target + COST
        tp = e * (1 + side * max(need, 0.002))
        p = open_pos('MT', c['sym'], c['j'], t, e, side, N, d, lev)
        p.update(stop=stop, tp=tp, leg=leg, want=want)
        return p, ''

    def step_chain(c, a, b):
        """Walk the chain's 5m bars with a <= open_time < b."""
        t, x = m5(c['sym'], a, b)
        for k in range(len(t)):
            if c['done']: return
            p = c['pos']; o, h, l, cl = x[k]; tb = int(t[k])
            if tb < c['next_check']:
                c['lo'] = min(c['lo'], l); c['hi'] = max(c['hi'], h); continue
            side = p['side']
            hit_stop = (h >= p['stop']) if side < 0 else (l <= p['stop'])
            hit_tp = (l < p['tp']) if side < 0 else (h > p['tp'])
            if hit_stop:
                px = max(o, p['stop']) if side < 0 else min(o, p['stop'])
            elif hit_tp:
                px = min(o, p['tp']) if side < 0 else max(o, p['tp'])
            elif tb + M5 >= c['until']:
                px = cl
            else:
                c['lo'] = min(c['lo'], l); c['hi'] = max(c['hi'], h); continue
            pnl = p['N'] * (side * (px / p['e'] - 1) - COST) - impact(p['N'], c['j'], bi(tb))
            why = 'STOP' if hit_stop else 'TARGET' if hit_tp else 'TIME'
            close(p, pnl, tb + M5, why, dict(leg=p['leg'], want=round(p.get('want', p['N']), 2), tp=p['tp'], e=p['e'], px=px))
            c['realized'] += pnl; c['legs'].append((p['leg'], why, round(pnl, 4)))
            if why != 'STOP' or p['leg'] >= 3:
                c['done'] = True; c['end'] = why if why != 'STOP' else 'ALL_WRONG'; return
            # next leg: stop from what is already known
            if fixed:
                lo = min(c['lo'], o); hi = max(c['hi'], o, px)
            else:   # old: the whole 1h bar that is still open (future prices inside the hour)
                hh = bi(tb); a1 = bi(c['t1'])
                lo = min(c['lo'], np.nanmin(L[a1:hh + 1, c['j']])); hi = max(c['hi'], np.nanmax(Hh[a1:hh + 1, c['j']]))
            leg = p['leg'] + 1
            stop = lo * 0.99 if leg == 2 else hi * 1.01
            np_, why2 = mart_leg(c, leg, px, stop, tb + M5, bi(tb))
            if np_ is None:
                c['done'] = True; c['end'] = why2; return
            c['pos'] = np_; c['next_check'] = tb + M5
            c['lo'] = min(c['lo'], l); c['hi'] = max(c['hi'], h)

    for hh in range(h0, min(NB, h1)):
        th = T0 + hh * H
        # baseline exits up to this hour
        for p in [p for p in A.open if p['st'] not in ('MT',) and p['exit_t'] is not None and p['exit_t'] <= th]:
            close(p, p['pnl'], p['exit_t'], p.get('why', ''))
        # chains walk this hour
        for c in chains:
            if not c['done']: step_chain(c, th, th + H)
        # new entries this hour
        while ci < len(cand) and cand[ci]['t'] < th + H:
            cd = cand[ci]; ci += 1
            if cd['t'] < th: continue
            for p in [p for p in A.open if p['st'] != 'MT' and p['exit_t'] is not None and p['exit_t'] <= cd['t']]:
                close(p, p['pnl'], p['exit_t'], p.get('why', ''))
            if A.killed: continue
            if cd['kind'] == 'BASE':
                r = cd['r']
                if A.held(r.symbol): continue
                if r.strategy in maxc and sum(p['st'] == r.strategy for p in A.open) >= maxc[r.strategy]: continue
                if len(A.open) >= 30: continue
                risk = A.cash * pct[r.strategy]; N = risk / r.d
                j = cd['j']; ia = bi(r.entry_t)
                cp = volcap(j, ia) if j >= 0 else None
                if cp is not None and N > cp: N = cp; risk = N * r.d
                if A.margin() + N / r.lev > 0.68 * A.cash: continue
                if A.riskused() + risk > 0.40 * A.cash: continue
                pnl = r.R * risk - (impact(N, j, ia) if j >= 0 else 0)
                p = open_pos(r.strategy, r.symbol, j, int(r.entry_t), O[ia, j] if j >= 0 else np.nan, r.side, N, r.d, r.lev,
                             exit_t=int(r.exit_t))
                p['pnl'] = pnl
            elif cd['kind'] == 'EXH':
                if A.held(cd['sym']): continue
                tr = exh_trade(cd['sym'], cd['s'])
                if not tr or 'skip' in tr: continue
                h = bi(cd['t']); cap = volcap(cd['j'], h)
                if cap is None: continue
                d = tr['d']; N = min(A.cash * pct['EXH'] / d, cap); lev = lev_of(d)
                if A.can('EXH', N, d, lev, maxc['EXH']): continue
                p = open_pos('EXH', cd['sym'], cd['j'], cd['t'], tr['e'], -1, N, d, lev, exit_t=tr['exit_t'])
                p['pnl'] = tr['R'] * N * d - impact(N, cd['j'], h); p['why'] = 'EXH'
            else:   # MART leg 1
                if A.held(cd['sym']) or sum(not c['done'] for c in chains) >= 3: continue
                t, x = m5(cd['sym'], cd['t'], cd['t'] + M5)
                if len(t) == 0: continue
                s = cd['s']; e = x[0, 0]
                if not (s['stop'] > e * 1.005 and s['target'] < e * 0.995): continue
                d = (s['stop'] - e) / e
                if d > 0.35: continue
                h = bi(cd['t']); cap = volcap(cd['j'], h)
                if cap is None: continue
                N = min(A.cash * pct['MT'] / d, cap); lev = lev_of(d)
                if A.can('MT', N, d, lev): continue
                p = open_pos('MT', cd['sym'], cd['j'], cd['t'], e, -1, N, d, lev)
                p.update(stop=s['stop'], tp=s['target'], leg=1)
                c = dict(sym=cd['sym'], j=cd['j'], t1=cd['t'], until=cd['t'] + 168 * H, n1=N, goal=N * d, realized=0.0,
                         pos=p, done=False, legs=[], lo=e, hi=e, next_check=cd['t'], end=None,
                         ev_t=str(cd['ev'].t), pump=round(cd['ev'].chg24, 3))
                chains.append(c)
                step_chain(c, cd['t'], th + H)
        for p in [p for p in A.open if p['st'] != 'MT' and p['exit_t'] is not None and p['exit_t'] <= th + H]:
            close(p, p['pnl'], p['exit_t'], p.get('why', ''))
        # hourly equity
        u = 0.0
        for p in A.open:
            px = C[hh, p['j']] if p['j'] >= 0 else np.nan
            if px == px and p['e'] == p['e']: u += p['side'] * (px / p['e'] - 1) * p['N']
        e_ = A.cash + u; A.peak = max(A.peak, e_); dd = 1 - e_ / A.peak; A.mdd = max(A.mdd, dd)
        if dd >= 0.6: A.killed = True
        eq.append((th + H, e_))
        if ci >= len(cand) and not A.open and all(c['done'] for c in chains): break
    return A, pd.DataFrame(out), chains, pd.DataFrame(eq, columns=['t', 'eq'])


if __name__ == '__main__':
    mode, fixed = sys.argv[1], sys.argv[2] == '1'
    st = int(pd.Timestamp(sys.argv[3], tz='UTC').value // 10**6) if len(sys.argv) > 3 else None
    en = int(pd.Timestamp(sys.argv[4], tz='UTC').value // 10**6) if len(sys.argv) > 4 else None
    A, out, ch, eq = run(mode, fixed, st, en)
    print(json.dumps(dict(mode=mode, fixed=fixed, cash=round(A.cash, 1), mdd=round(A.mdd, 3),
                          n={k: int(v) for k, v in out.st.value_counts().items()}), ensure_ascii=False))
