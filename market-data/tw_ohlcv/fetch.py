# 台股 2026/01～08 日K（開高低收量）＋三大法人逐日 補資料（Chi 2026-12-01，App K線要用）。GitHub Actions 免費跑。
#   python fetch.py twse  -> out/twse_2026a.parquet   (date, code, open, high, low, close, volume, value, foreign_net, trust_net, dealer_net)
#   python fetch.py tpex  -> out/tpex_2026a.parquet
import re, sys, time, os
import pandas as pd, requests, urllib3
urllib3.disable_warnings()
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "zh-TW,zh;q=0.9"}
S = requests.Session(); os.makedirs("out", exist_ok=True)
D0, D1 = os.environ.get("D0", "2026-01-01"), os.environ.get("D1", "2026-08-25")

def num(s):
    s = str(s).replace(",", "").strip()
    try: return float(s)
    except ValueError: return None

def get(url, params, tries=5):
    for i in range(tries):
        try:
            return S.get(url, params=params, headers=H, timeout=60, verify=False).json()
        except Exception as e:
            print("retry", i, url, params, e, flush=True); time.sleep(5 * (i + 1))
    return None

def pick(tables, must):
    for t in tables or []:
        f = [str(x).strip() for x in (t.get("fields") or [])]
        if all(any(m in x for x in f) for m in must): return f, t.get("data") or []
    return None, []

def col(f, *names):
    for n in names:                      # 先找完全相同的欄名（避免「外資自營商買賣超股數」被當成「自營商買賣超股數」）
        if n in f: return f.index(n)
    for n in names:
        for i, x in enumerate(f):
            if n in x: return i
    return None

def rows_px(f, data, ds, out, codek):
    ic, io, ih, il, iz, iv, im = col(f, codek), col(f, "開盤"), col(f, "最高"), col(f, "最低"), col(f, "收盤"), col(f, "成交股數"), col(f, "成交金額")
    for r in data:
        c = str(r[ic]).strip()
        if re.fullmatch(r"\d{4}", c): out.append((ds, c, num(r[io]), num(r[ih]), num(r[il]), num(r[iz]), num(r[iv]), num(r[im])))

def twse():
    px, ins = [], []
    for d in pd.bdate_range(D0, D1):
        ds = d.strftime("%Y%m%d")
        j = get("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX", {"date": ds, "type": "ALLBUT0999", "response": "json"})
        f, data = pick((j or {}).get("tables"), ["證券代號", "開盤價"])
        if f: rows_px(f, data, ds, px, "證券代號")
        time.sleep(3)
        j = get("https://www.twse.com.tw/rwd/zh/fund/T86", {"date": ds, "selectType": "ALLBUT0999", "response": "json"})
        f = [str(x).strip() for x in ((j or {}).get("fields") or [])]; data = (j or {}).get("data") or []
        if not f: f, data = pick((j or {}).get("tables"), ["證券代號", "投信"])
        if f:
            ic, ifn, it, idl = col(f, "證券代號"), col(f, "外陸資買賣超股數(不含外資自營商)", "外資買賣超"), col(f, "投信買賣超"), col(f, "自營商買賣超股數")
            for r in data:
                c = str(r[ic]).strip()
                if re.fullmatch(r"\d{4}", c): ins.append((ds, c, num(r[ifn]), num(r[it]), num(r[idl])))
        print(ds, len(px), len(ins), flush=True)
        time.sleep(3)
    save("twse", px, ins)

def tpex():
    px, ins = [], []
    for d in pd.bdate_range(D0, D1):
        ds = d.strftime("%Y%m%d"); roc = f"{d.year-1911:03d}/{d.month:02d}/{d.day:02d}"
        j = get("https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes", {"date": d.strftime("%Y/%m/%d"), "id": "", "response": "json"})
        f, data = pick((j or {}).get("tables"), ["代號", "開盤"])
        if f: rows_px(f, data, ds, px, "代號")
        time.sleep(0.6)
        j = get("https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade", {"type": "Daily", "sect": "EW", "date": roc, "id": "", "response": "json"})
        t = (j or {}).get("tables") or []
        for r in (t[0].get("data") if t else []) or []:
            if len(r) >= 24 and re.fullmatch(r"\d{4}", r[0].strip()): ins.append((ds, r[0].strip(), num(r[10]), num(r[13]), num(r[22])))
        print(ds, len(px), len(ins), flush=True)
        time.sleep(0.6)
    save("tpex", px, ins)

def save(m, px, ins):
    a = pd.DataFrame(px, columns=["date", "code", "open", "high", "low", "close", "volume", "value"])
    b = pd.DataFrame(ins, columns=["date", "code", "foreign_net", "trust_net", "dealer_net"])
    a.merge(b, on=["date", "code"], how="left").to_parquet(f"out/{m}_{os.environ.get('TAG', '2026a')}.parquet")
    print("saved", m, len(a), len(b), a.date.nunique(), flush=True)

{"twse": twse, "tpex": tpex}[sys.argv[1]]()
