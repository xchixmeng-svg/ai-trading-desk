import requests, json
H={"User-Agent":"Mozilla/5.0","Accept":"application/json"}
for u in ["https://openapi.twse.com.tw/v1/opendata/t187ap11_L","https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap11_O","https://openapi.twse.com.tw/v1/opendata/t187ap12_L"]:
    try:
        r=requests.get(u,headers=H,timeout=60); j=r.json()
        print(u, r.status_code, type(j), len(j)); print(json.dumps(j[:2],ensure_ascii=False)[:1500])
        print("keys", list(j[0].keys()) if j else None)
    except Exception as e: print(u,"ERR",e)
# mopsov from Actions?
try:
    r=requests.post("https://mopsov.twse.com.tw/mops/web/ajax_stapap1",data=dict(encodeURIComponent=1,step=1,firstin=1,off=1,queryName="co_id",inpuType="co_id",TYPEK="all",isnew="false",co_id="2330",year="114",month="11"),headers=H,timeout=30)
    print("mopsov",r.status_code,len(r.text))
except Exception as e: print("mopsov ERR",e)
