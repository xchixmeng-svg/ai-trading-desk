# FRED 總經序列（信用利差、實質利率；Chi 2026-12-02 研究影片指標）。GitHub Actions 免費跑。
import io, os, time, requests, pandas as pd
os.makedirs("out", exist_ok=True)
IDS = ["BAA10Y", "AAA10Y", "DFII10", "DGS10", "T10Y2Y", "T10Y3M", "BAMLH0A0HYM2", "BAMLC0A4CBBB", "DFF", "T10YIE", "NFCI", "STLFSI4", "VIXCLS"]
out = []
for s in IDS:
    for i in range(4):
        try:
            r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": s}, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            x = pd.read_csv(io.StringIO(r.text)); x.columns = ["date", "value"]
            x["value"] = pd.to_numeric(x.value, errors="coerce"); x["id"] = s
            out.append(x.dropna()); print(s, len(x), x.date.min(), x.date.max(), flush=True); break
        except Exception as e:
            print("retry", s, e, flush=True); time.sleep(5)
pd.concat(out).to_csv("out/fred_macro.csv", index=False)
