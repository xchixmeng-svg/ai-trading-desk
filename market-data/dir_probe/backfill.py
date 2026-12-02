# 董監持股（全體董監持股合計、設質合計）全市場回補：公開資訊觀測站 ajax_stapap1，一個月一個 job
import sys, time, re, requests, pandas as pd
from html.parser import HTMLParser
roc_y, m = int(sys.argv[1]), int(sys.argv[2])
codes = open(sys.argv[3] if len(sys.argv) > 3 else "codes.txt").read().split()
H = {"User-Agent": "Mozilla/5.0"}
S = requests.Session()
def num(s):
    try: return float(s.replace(",", "").strip())
    except Exception: return None
def parse(t):
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S)
    for r in rows:
        td = [re.sub(r"<[^>]+>", "", x).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
        if td and td[0] == "全體董監持股合計" and len(td) >= 5:
            return num(td[1]), num(td[4])
    return None, None
out = []
for i, c in enumerate(codes):
    dh = dp = None
    for a in range(4):
        try:
            r = S.post("https://mopsov.twse.com.tw/mops/web/ajax_stapap1", headers=H, timeout=30, data=dict(
                encodeURIComponent=1, step=1, firstin=1, off=1, queryName="co_id", inpuType="co_id", TYPEK="all",
                isnew="false", co_id=c, year=str(roc_y), month=f"{m:02d}"))
            if "頻繁" in r.text or "Overrun" in r.text:
                time.sleep(30); continue
            dh, dp = parse(r.text); break
        except Exception as e:
            time.sleep(5)
    out.append((c, f"{roc_y+1911}-{m:02d}", dh, dp))
    if i % 100 == 0:
        print(i, c, dh, dp, flush=True)
        pd.DataFrame(out, columns=["code", "ym", "dh", "dp"]).to_csv(f"out/dir_{roc_y+1911}{m:02d}.csv", index=False)   # 中途存檔，超時也不會全丟
    time.sleep(0.4)
pd.DataFrame(out, columns=["code", "ym", "dh", "dp"]).to_csv(f"out/dir_{roc_y+1911}{m:02d}.csv", index=False)
print("done", sum(1 for x in out if x[2] is not None), len(out))
