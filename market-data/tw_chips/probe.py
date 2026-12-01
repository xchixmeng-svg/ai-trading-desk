# Probe endpoints for chip data (Chi, 2026-12-01). Prints structure only.
import re, requests, urllib3
urllib3.disable_warnings()
H={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64)","Accept-Language":"zh-TW,zh;q=0.9"}
S=requests.Session()
print("== TDCC ==")
r=S.get("https://www.tdcc.com.tw/portal/zh/smWeb/qryStock",headers=H,timeout=60,verify=False)
print(r.status_code,len(r.text))
tok=re.findall(r'name="SYNCHRONIZER_TOKEN"[^>]*value="([^"]+)"',r.text) or re.findall(r'value="([^"]+)"[^>]*name="SYNCHRONIZER_TOKEN"',r.text)
dates=re.findall(r'<option value="(\d{8})"',r.text)
print("token",tok[:1],"dates",len(dates),dates[:3],dates[-3:])
forms=re.findall(r'<input[^>]+>',r.text)[:30];print("\n".join(forms))
if tok and dates:
    d={"SYNCHRONIZER_TOKEN":tok[0],"SYNCHRONIZER_URI":"/portal/zh/smWeb/qryStock","method":"submit","firDate":dates[0],"scaDate":dates[-1],"sqlMethod":"StockNo","stockNo":"2330","stockName":""}
    r2=S.post("https://www.tdcc.com.tw/portal/zh/smWeb/qryStock",data=d,headers=H,timeout=60,verify=False)
    t=re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",r2.text));i=t.find("持股/單位數分級");print(r2.status_code,t[i:i+900])
print("== MOPS stapap1 ==")
for host in ("https://mopsov.twse.com.tw","https://mops.twse.com.tw"):
    try:
        p={"encodeURIComponent":"1","step":"1","firstin":"1","off":"1","queryName":"co_id","inpuType":"co_id","TYPEK":"all","isnew":"false","co_id":"2330","year":"113","month":"06"}
        r=S.post(host+"/mops/web/ajax_stapap1",data=p,headers=H,timeout=60,verify=False)
        t=re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",r.text));print(host,r.status_code,len(r.text),t[:1500])
    except Exception as e: print(host,"ERR",e)
print("== TPEX inst ==")
r=S.get("https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade",params={"type":"Daily","sect":"EW","date":"109/01/02","id":"","response":"json"},headers=H,timeout=60,verify=False)
print(r.status_code,r.text[:600])
