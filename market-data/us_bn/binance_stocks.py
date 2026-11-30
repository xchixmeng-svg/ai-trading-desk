# Binance US-stock perpetuals (Chi, 2026-11-30). Runs on GitHub Actions.
# Finds stock perps from the public data.binance.vision bucket (symbols first listed in 2026+ whose base is a
# real US ticker on Yahoo), then saves:
#   bn_stock_list.csv      symbol, ticker, first month on Binance, Yahoo first date
#   bn_klines_1h.parquet   Binance perp 1h klines (all months available)
#   bn_funding.parquet     Binance funding rate history
#   stock_prices.parquet   Yahoo daily history of those tickers since 2006 (split-adjusted close + adj close)
import io, os, re, time, zipfile
import pandas as pd, requests, yfinance as yf

OUT = "out"; os.makedirs(OUT, exist_ok=True)
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision/"

def ls(prefix):
    keys, pre, marker = [], [], ""
    while True:
        for i in range(6):
            try:
                r = requests.get(S3, params={"delimiter": "/", "prefix": prefix, "marker": marker}, timeout=60).text; break
            except Exception as e:
                print("retry", prefix, e, flush=True); time.sleep(10)
        pre += re.findall(r"<Prefix>([^<]+)</Prefix>", r)[1:] if "<CommonPrefixes>" in r else []
        keys += re.findall(r"<Key>([^<]+)</Key>", r)
        if "<IsTruncated>true</IsTruncated>" not in r: break
        marker = (re.findall(r"<NextMarker>([^<]+)</NextMarker>", r) or keys[-1:] or pre[-1:])[0]
    return keys, pre

_, syms = ls("data/futures/um/monthly/klines/")
syms = [p.rstrip("/").split("/")[-1] for p in syms]
print("all um symbols", len(syms), flush=True)
US = set(requests.get("https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/all/all_tickers.txt", timeout=60).text.split())
US |= {"SPY", "QQQ", "IWM", "GLD", "SLV", "USO", "DIA"}
print("US tickers", len(US), flush=True)
cand = []
for s in syms:
    if not s.endswith("USDT") or s.startswith("1000") or s[:-4] not in US: continue
    k, _ = ls(f"data/futures/um/monthly/klines/{s}/1h/")
    months = sorted(re.findall(r"(\d{4}-\d{2})\.zip$", " ".join(k)))
    months = sorted(set(re.findall(r"-(\d{4}-\d{2})\.zip", " ".join(k))))
    if months and months[0] >= "2026-01": cand.append((s, months))
print("listed 2026+", len(cand), [c[0] for c in cand], flush=True)

rows, px = [], []
for s, months in cand:
    t = s[:-4]
    try:
        h = yf.Ticker(t).history(start="2006-01-01", auto_adjust=False, actions=False)
    except Exception:
        h = pd.DataFrame()
    if len(h) < 500: continue                       # not a real long-history US stock -> crypto coin
    h = h.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adjclose", "Volume": "volume"})
    h["date"] = pd.to_datetime(h["date"]).dt.tz_localize(None); h["ticker"] = t
    px.append(h[["date", "ticker", "open", "high", "low", "close", "adjclose", "volume"]])
    rows.append((s, t, months[0], str(h.date.min().date()), len(h)))
L = pd.DataFrame(rows, columns=["symbol", "ticker", "binance_first_month", "yahoo_first_date", "yahoo_days"])
L.to_csv(f"{OUT}/bn_stock_list.csv", index=False); print(L.to_string(), flush=True)
pd.concat(px).to_parquet(f"{OUT}/stock_prices.parquet", index=False)

def getzip(path, names):
    r = requests.get(DL + path, timeout=120)
    if r.status_code != 200: return None
    z = zipfile.ZipFile(io.BytesIO(r.content)); d = pd.read_csv(z.open(z.namelist()[0]), header=None)
    if not str(d.iloc[0, 0]).lstrip("-").isdigit(): d = d.iloc[1:]
    d = d.iloc[:, :len(names)]; d.columns = names; return d

K, F = [], []
KN = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
for s, t, *_ in rows:
    months = dict(cand)[s]
    for m in months:
        d = getzip(f"data/futures/um/monthly/klines/{s}/1h/{s}-1h-{m}.zip", KN)
        if d is not None: d["symbol"] = s; K.append(d)
        f = getzip(f"data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip", ["calc_time", "funding_interval_hours", "last_funding_rate"])
        if f is not None: f["symbol"] = s; F.append(f)
    print(s, len(K), len(F), flush=True)
if K: pd.concat(K).astype({c: float for c in KN}).to_parquet(f"{OUT}/bn_klines_1h.parquet", index=False)
if F: pd.concat(F).astype({"calc_time": float, "funding_interval_hours": float, "last_funding_rate": float}).to_parquet(f"{OUT}/bn_funding.parquet", index=False)
print("done", len(rows), "stock perps")
