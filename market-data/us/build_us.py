# US stock research data (Chi, 2026-11-30). Runs on GitHub Actions (free, public repo).
# Output -> release "us-data":
#   members.csv      historical S&P 500 membership (fja05680/sp500), one row per change date
#   prices.parquet   daily OHLCV (split-adjusted close + adj close) for every ticker ever in the S&P 500 since 2007
#   index.parquet    ^GSPC ^NDX ^VIX SPY QQQ
#   revenue.parquet  SEC XBRL revenue facts with filed date (no look-ahead)
#   coverage.txt     how many members have no price data (delisted etc.)
import io, json, os, sys, time, zipfile
import pandas as pd, requests, yfinance as yf

OUT = "out"; os.makedirs(OUT, exist_ok=True)
GH = {"Authorization": f"Bearer {os.environ.get('GH_TOKEN','')}"} if os.environ.get("GH_TOKEN") else {}
UA = {"User-Agent": "Chi personal research xchixmeng@users.noreply.github.com"}
log = open(f"{OUT}/coverage.txt", "w")
def say(*a):
    s = " ".join(map(str, a)); print(s, flush=True); log.write(s + "\n"); log.flush()

# 1) historical membership
lst = requests.get("https://api.github.com/repos/fja05680/sp500/contents/", headers=GH, timeout=60).json()
name = sorted(x["name"] for x in lst if x["name"].startswith("S&P 500 Historical Components") and x["name"].endswith(".csv"))[-1]
url = [x["download_url"] for x in lst if x["name"] == name][0]
mem = pd.read_csv(io.StringIO(requests.get(url, timeout=120).text))
mem.columns = ["date", "tickers"]; mem["date"] = pd.to_datetime(mem["date"])
mem = mem[mem.date >= "2006-01-01"].reset_index(drop=True)
mem.to_csv(f"{OUT}/members.csv", index=False)
allt = sorted({t.strip() for s in mem.tickers for t in s.split(",") if t.strip()})
say("membership file", name, "rows", len(mem), "distinct tickers since 2006", len(allt))

# 2) prices
def yfsym(t): return t.replace(".", "-")
frames, missing = [], []
for i in range(0, len(allt), 80):
    batch = allt[i:i + 80]; syms = [yfsym(t) for t in batch]
    for k in range(3):
        try:
            d = yf.download(syms, start="2006-01-01", auto_adjust=False, actions=False, group_by="ticker", threads=True, progress=False)
            break
        except Exception as e:
            print("retry", e); time.sleep(20)
    for t, s in zip(batch, syms):
        try:
            x = d[s].dropna(subset=["Close"]) if len(syms) > 1 else d.dropna(subset=["Close"])
        except KeyError:
            x = pd.DataFrame()
        if len(x) == 0: missing.append(t); continue
        x = x.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adjclose", "Volume": "volume"})
        x["ticker"] = t; frames.append(x[["date", "ticker", "open", "high", "low", "close", "adjclose", "volume"]])
    print(i, len(frames), len(missing), flush=True); time.sleep(2)
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"]).dt.tz_localize(None)
P.to_parquet(f"{OUT}/prices.parquet", index=False)
say("prices: tickers with data", P.ticker.nunique(), "missing", len(missing), "rows", len(P))
say("missing tickers:", " ".join(missing))
# member-days coverage: share of (date, member) pairs that have a price
have = set(P.ticker.unique()); tot = hit = 0
for s in mem.tickers:
    ts = [t for t in s.split(",") if t]; tot += len(ts); hit += sum(t in have for t in ts)
say(f"member coverage across change dates: {hit}/{tot} = {hit/tot:.1%}")

I = yf.download(["^GSPC", "^NDX", "^VIX", "SPY", "QQQ"], start="2006-01-01", auto_adjust=False, actions=False, group_by="ticker", progress=False)
ix = []
for s in ["^GSPC", "^NDX", "^VIX", "SPY", "QQQ"]:
    x = I[s].dropna(subset=["Close"]).reset_index().rename(columns=str.lower).rename(columns={"adj close": "adjclose"}); x["ticker"] = s; ix.append(x)
pd.concat(ix).to_parquet(f"{OUT}/index.parquet", index=False)

# 3) SEC revenue with filed dates
def secget(u, **k):
    t = k.pop("timeout", 120)
    for i in range(5):
        r = requests.get(u, headers=UA, timeout=t, **k)
        say("SEC", u, r.status_code, r.headers.get("content-type"))
        if r.status_code == 200: return r
        say(r.text[:300]); time.sleep(15)
    raise SystemExit("SEC blocked")
tk = secget("https://www.sec.gov/files/company_tickers.json").json()
cik = {v["ticker"].upper(): int(v["cik_str"]) for v in tk.values()}
r = secget("https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip", timeout=1800, stream=True)
zp = f"{OUT}/../cf.zip"
with open(zp, "wb") as f:
    for ch in r.iter_content(1 << 22): f.write(ch)
say("companyfacts.zip bytes", os.path.getsize(zp))
CON = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
       "SalesRevenueNet", "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RevenuesNetOfInterestExpense",
       "TotalRevenuesAndOtherIncome", "InterestAndDividendIncomeOperating", "EarningsPerShareDiluted", "NetIncomeLoss"]
want = {}
for t in have:
    c = cik.get(t.upper()) or cik.get(t.upper().replace(".", "-"))
    if c: want[c] = t
rows = []
with zipfile.ZipFile(zp) as z:
    for c, t in want.items():
        try: j = json.loads(z.read(f"CIK{c:010d}.json"))
        except KeyError: continue
        g = j.get("facts", {}).get("us-gaap", {})
        for con in CON:
            for unit, vals in g.get(con, {}).get("units", {}).items():
                for v in vals:
                    rows.append((t, c, con, unit, v.get("start"), v.get("end"), v.get("val"), v.get("filed"), v.get("form"), v.get("fy"), v.get("fp")))
R = pd.DataFrame(rows, columns=["ticker", "cik", "concept", "unit", "start", "end", "val", "filed", "form", "fy", "fp"])
R.to_parquet(f"{OUT}/revenue.parquet", index=False)
say("SEC: tickers mapped", len(want), "with facts", R.ticker.nunique(), "rows", len(R))
say("tickers with price but no CIK (renamed/delisted):", " ".join(sorted(have - set(want.values()))))
