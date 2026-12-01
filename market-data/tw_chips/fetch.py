# Taiwan chip-data backfill (Chi, 2026-12-01). Runs on GitHub Actions (free, public repo).
#   python fetch.py tpex                -> out/tpex_inst_2020_2025.parquet   (date, code, foreign_net, trust_net, dealer_net; shares)
#   python fetch.py tdcc  SHARD NSHARD  -> out/tdcc_SHARD.parquet            (date, code, lvl 1..15/16=total, people, shares, pct)
#   python fetch.py mops  SHARD NSHARD  -> out/mops_dir_SHARD.parquet        (ym, code, dir_hold, dir_pledge, major_hold, major_pledge)
import re, sys, time, os, datetime as dt
import pandas as pd, requests, urllib3
urllib3.disable_warnings()
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "zh-TW,zh;q=0.9"}
S = requests.Session(); os.makedirs("out", exist_ok=True)
CODES = open("codes.txt").read().split()
num = lambda s: float(s.replace(",", "").replace("%", "")) if re.fullmatch(r"-?[\d,\.]+%?", s.strip() or "x") else None

def req(fn, tries=5, wait=3):
    for i in range(tries):
        try: return fn()
        except Exception as e:
            print("retry", i, e, flush=True); time.sleep(wait * (i + 1))
    return None

def tpex():
    rows = []
    for d in pd.bdate_range("2020-01-01", "2025-12-31"):
        p = {"type": "Daily", "sect": "EW", "date": f"{d.year-1911:03d}/{d.month:02d}/{d.day:02d}", "id": "", "response": "json"}
        j = req(lambda: S.get("https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade", params=p, headers=H, timeout=60, verify=False).json())
        t = (j or {}).get("tables") or []
        data = t[0].get("data") if t else []
        for r in data or []:
            if len(r) < 24 or not re.fullmatch(r"\d{4}", r[0].strip()): continue
            rows.append((int(d.strftime("%Y%m%d")), r[0].strip(), num(r[10]), num(r[13]), num(r[22])))
        if d.day == 1 or d.dayofweek == 4 and d.day <= 7: print(d.date(), len(rows), flush=True)
        time.sleep(0.4)
    pd.DataFrame(rows, columns=["date", "code", "foreign_net", "trust_net", "dealer_net"]).to_parquet("out/tpex_inst_2020_2025.parquet")

def tdcc(k, n):
    U = "https://www.tdcc.com.tw/portal/zh/smWeb/qryStock"
    def page():
        r = S.get(U, headers=H, timeout=60, verify=False)
        return re.findall(r'name="SYNCHRONIZER_TOKEN" value="([^"]+)"', r.text)[0], re.findall(r'<option value="(\d{8})"', r.text)
    tok, dates = req(page); rows = []
    codes = CODES[k::n]
    for ci, c in enumerate(codes):
        for d in dates:
            got = None
            for a in range(4):
                try:
                    r = S.post(U, data={"SYNCHRONIZER_TOKEN": tok, "SYNCHRONIZER_URI": "/portal/zh/smWeb/qryStock", "method": "submit",
                                        "firDate": dates[0], "scaDate": d, "sqlMethod": "StockNo", "stockNo": c, "stockName": ""}, headers=H, timeout=60, verify=False)
                    nt = re.findall(r'name="SYNCHRONIZER_TOKEN" value="([^"]+)"', r.text)
                    if nt: tok = nt[0]
                    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))
                    i = t.find("占集保庫存數比例 (%)")
                    if i < 0:
                        if "查無此資料" in t: got = []; break
                        tok, _ = req(page); continue
                    m = re.findall(r" (\d{1,2}) ([\d,]+-[\d,]+|[\d,]+以上|合 計|差異數調整[^\d]*) ([\d,]+) ([\d,]+) ([\d\.]+)", t[i:i + 3000])
                    got = [(int(d), c, int(x[0]), num(x[2]), num(x[3]), float(x[4])) for x in m]; break
                except Exception as e:
                    print("err", c, d, e, flush=True); time.sleep(5)
            rows += got or []
            time.sleep(0.25)
        if ci % 10 == 0: print(k, ci, len(codes), c, len(rows), flush=True)
        if ci % 25 == 0: pd.DataFrame(rows, columns=["date", "code", "lvl", "people", "shares", "pct"]).to_parquet(f"out/tdcc_{k}.parquet")
    pd.DataFrame(rows, columns=["date", "code", "lvl", "people", "shares", "pct"]).to_parquet(f"out/tdcc_{k}.parquet")

def mops(k, n):
    U = "https://mopsov.twse.com.tw/mops/web/ajax_stapap1"; rows = []
    months = [(y, m) for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 10)]
    codes = CODES[k::n]
    for ci, c in enumerate(codes):
        for y, m in months:
            p = {"encodeURIComponent": "1", "step": "1", "firstin": "1", "off": "1", "queryName": "co_id", "inpuType": "co_id", "TYPEK": "all",
                 "isnew": "false", "co_id": c, "year": str(y - 1911), "month": f"{m:02d}"}
            html = None
            for a in range(4):
                try:
                    r = S.post(U, data=p, headers=H, timeout=60, verify=False)
                    if "安全性考量" in r.text or "查詢過於頻繁" in r.text: print("blocked", c, y, m, flush=True); time.sleep(60 * (a + 1)); continue
                    html = r.text; break
                except Exception as e: print("err", e, flush=True); time.sleep(10)
            if not html: continue
            dh = dp = mh = mp = 0.0; seen = False
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
                td = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
                if len(td) < 5: continue
                title = td[0]; cur = num(td[3]) if len(td) > 3 else None; pl = num(td[4]) if len(td) > 4 else None
                if cur is None: continue
                seen = True
                if ("董事" in title or "監察人" in title) and "本人" in title and "代表人" not in title: dh += cur; dp += pl or 0
                elif "大股東" in title and "本人" in title: mh += cur; mp += pl or 0
            if seen: rows.append((y * 100 + m, c, dh, dp, mh, mp))
            time.sleep(1.2)
        if ci % 5 == 0:
            print(k, ci, len(codes), c, len(rows), flush=True)
            pd.DataFrame(rows, columns=["ym", "code", "dir_hold", "dir_pledge", "major_hold", "major_pledge"]).to_parquet(f"out/mops_dir_{k}.parquet")
    pd.DataFrame(rows, columns=["ym", "code", "dir_hold", "dir_pledge", "major_hold", "major_pledge"]).to_parquet(f"out/mops_dir_{k}.parquet")

if __name__ == "__main__":
    w = sys.argv[1]
    if w == "tpex": tpex()
    elif w == "tdcc": tdcc(int(sys.argv[2]), int(sys.argv[3]))
    elif w == "mops": mops(int(sys.argv[2]), int(sys.argv[3]))
