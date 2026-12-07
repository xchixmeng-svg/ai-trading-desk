"""LH_SHORT (插針反轉 / 空弱勢反彈): 11/04 (Chi). Short a rebound that fails BELOW the prior high, after the 4h trend
has turned down, only on coins weaker than BTC and not in a daily uptrend. Backtest 2024-02 .. 2026-10 (224 coins,
point-in-time top 100, scratch research): 422 trades, win 41 %, PF 1.63 with a full exit at the target; with half at the
target and the rest trailed above each new 4h lower high: PF 1.83, every year positive (2026 +59 R).

Rules, all on CLOSED 4h bars (o, h, l, c lists oldest -> newest; the last element is the latest closed bar):
  peak p    high[p] is the highest of bars [p-42, p+7] and >= the lowest low of the 180 bars before it x 1.20
  break b   the first close below the last confirmed higher low (pivot K=3) before p, within 60 bars of p
  rebound k after b: high[k] is the highest since the latest low (or the previous rebound), below the previous high
            (the peak, then the previous rebound high), and the bar rejects (red close or upper wick >= body);
            at most 3 rebounds per peak, within 120 bars of p; a high at/above the peak ends the structure
  confluences at k (>= 2 needed): channel (line through the peak and the first lower-high pivot after b, touched within
            1 % and closed below), retest (high within 1 ATR of the broken higher low), fib (high in the 0.5..0.786
            retracement of the leg), wick (upper wick >= 2 x body and >= 1 ATR)
  entry     limit at close[k]; stop = high[k] x 1.002; target = peak - 0.5 x (peak - 180-bar low) (skip if the entry is
            already below it). The daily-structure and relative-strength filters are applied by the trader.
Plain Python on purpose: the service image has no numpy.
"""
from __future__ import annotations

K = 3
NAN = float("nan")


def pivots(h, l, k: int = K):
    """(index, price, known_at_index) of pivot highs / lows: k lower highs (higher lows) on each side."""
    ph, pl = [], []
    for j in range(k, len(h) - k):
        win_h = h[j - k:j + k + 1]
        win_l = l[j - k:j + k + 1]
        if h[j] == max(win_h) and h[j] > max(h[j - k:j]):
            ph.append((j, float(h[j]), j + k))
        if l[j] == min(win_l) and l[j] < min(l[j - k:j]):
            pl.append((j, float(l[j]), j + k))
    return ph, pl


def atr(h, l, c, n: int = 14):
    out = [NAN] * len(h)
    tr = [max(h[i], c[i - 1]) - min(l[i], c[i - 1]) for i in range(1, len(h))]
    s = 0.0
    for i in range(1, len(h)):
        s += tr[i - 1]
        if i > n:
            s -= tr[i - 1 - n]
        if i >= n:
            out[i] = s / n
    return out


def candidates(o, h, l, c):
    """Every short candidate in the lists: list of dicts (k, entry, stop, target, peak, confluences)."""
    o, h, l, c = (list(map(float, x)) for x in (o, h, l, c))
    n = len(c)
    out = []
    if n < 240:
        return out
    at = atr(h, l, c)
    ph, pl = pivots(h, l)
    body = [abs(c[i] - o[i]) for i in range(n)]
    up = [h[i] - max(o[i], c[i]) for i in range(n)]
    p = 230
    while p < n:
        if p + 7 >= n or not (h[p] >= max(h[p - 42:p + 8])):
            p += 1
            continue
        lo30 = min(l[p - 180:p])
        if h[p] < lo30 * 1.20:
            p += 1
            continue
        piv = [q for q in pl if q[0] < p and q[2] <= p]
        if not piv:
            p += 1
            continue
        hl = piv[-1][1]
        b = next((k for k in range(p + 1, min(n, p + 61)) if c[k] < hl), None)
        if b is None:
            p += 1
            continue
        target = h[p] - 0.5 * (h[p] - lo30)
        prev_hi, low_i, n_c, k = h[p], b, 0, b + 1
        end = min(n, p + 121)
        while k < end and n_c < 3:
            if l[k] < l[low_i]:
                low_i = k
            if h[k] >= h[p]:
                break
            rebound = max(h[low_i:k + 1]) if k > low_i else h[k]
            rej = (c[k] < o[k]) or (up[k] >= body[k])
            if k > low_i and h[k] >= rebound and h[k] < prev_hi and rej:
                cf = {}
                lh = [q for q in ph if b < q[0] < k and q[2] <= k and q[1] < h[p]]
                if lh:
                    j1, v1 = lh[0][0], lh[0][1]
                    slope = (v1 - h[p]) / (j1 - p)
                    line = h[p] + slope * (k - p)
                    cf["chan"] = bool(h[k] >= line * 0.99 and c[k] < line and slope < 0)
                else:
                    cf["chan"] = False
                cf["retest"] = bool(abs(h[k] - hl) <= at[k])
                leg_hi, leg_lo = prev_hi, l[low_i]
                cf["fib"] = bool(leg_hi > leg_lo and leg_lo + 0.5 * (leg_hi - leg_lo) <= h[k] <= leg_lo + 0.786 * (leg_hi - leg_lo))
                cf["wick"] = bool(up[k] >= 2 * body[k] and up[k] >= at[k])
                out.append({"k": k, "entry": c[k], "stop": h[k] * 1.002, "target": target,
                            "peak": h[p], "peak_i": p, "low30": lo30, "broken_hl": hl,
                            "confluences": cf, "n_conf": sum(cf.values()), "atr": at[k]})
                prev_hi, low_i, n_c = h[k], k, n_c + 1
            k += 1
        p = max(p + 1, b)
    return out


def latest_signal(o, h, l, c):
    """The candidate on the latest closed bar, if it qualifies (>= 2 confluences, entry above the target)."""
    last = len(c) - 1
    for cd in candidates(o, h, l, c):
        if cd["k"] == last and cd["n_conf"] >= 2 and cd["entry"] > cd["target"]:
            return cd
    return None


def daily_up(h, l) -> bool:
    """Daily structure 'up': the last two confirmed daily pivot highs AND lows (K=2) are both rising."""
    ph, pl = pivots(list(map(float, h)), list(map(float, l)), 2)
    if len(ph) < 2 or len(pl) < 2:
        return False
    return ph[-1][1] > ph[-2][1] and pl[-1][1] > pl[-2][1]


def daily_down(h, l) -> bool:
    """Daily structure 'down': the last two confirmed daily pivot highs AND lows (K=2) are both falling."""
    ph, pl = pivots(list(map(float, h)), list(map(float, l)), 2)
    if len(ph) < 2 or len(pl) < 2:
        return False
    return ph[-1][1] < ph[-2][1] and pl[-1][1] < pl[-2][1]


def trail_stop(h, l, c, fill_index: int, current_stop: float) -> float | None:
    """After the half target: stop just above (0.2 ATR) the newest confirmed 4h pivot high formed after the fill.
    Returns a lower stop than current_stop, or None."""
    h, l, c = (list(map(float, x)) for x in (h, l, c))
    ph, _ = pivots(h, l)
    at = atr(h, l, c)
    last = len(c) - 1
    if at[last] != at[last]:                         # NaN: not enough history
        return None
    best = None
    for j, v, known in ph:
        if j > fill_index and known <= last:
            cand = v + 0.2 * at[last]
            if cand < current_stop and c[last] < cand and (best is None or cand < best):
                best = cand
    return best
