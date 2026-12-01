# 信用利差替代：Yahoo 債券 ETF 與利率（FRED 抓不到時用）。
import os, yfinance as yf, pandas as pd
os.makedirs("out", exist_ok=True)
T = ["HYG", "JNK", "LQD", "IEF", "TLT", "SHY", "TIP", "^TNX", "^IRX", "^VIX", "^GSPC", "^SOX"]
x = yf.download(T, start="2000-01-01", auto_adjust=True, progress=False)["Close"]
x.to_csv("out/yahoo_credit.csv"); print(x.tail(3)); print(x.notna().sum())
