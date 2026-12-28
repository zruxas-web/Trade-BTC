"""Деривативні дані Binance: метрики (OI, лонг/шорт, тейкер) 5m з 2024, фандинг і премія з 2023 -> data/intraday/deriv/<NAME>.pkl (15m, індекс = момент, коли значення вже відоме)."""
import http.client, io, sys, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from engine import DIR
B = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/"; OUT = DIR / "deriv"; OUT.mkdir(exist_ok=True)
SYM = dict(BTC="BTCUSDT", ONDO="ONDOUSDT", HYPE="HYPEUSDT", PEPE="1000PEPEUSDT", ETH="ETHUSDT", SOL="SOLUSDT", XRP="XRPUSDT", DOGE="DOGEUSDT", LINK="LINKUSDT", AVAX="AVAXUSDT", SUI="SUIUSDT", SHIB="1000SHIBUSDT", WLD="WLDUSDT", NEAR="NEARUSDT", ENA="ENAUSDT", WIF="WIFUSDT")
def get(u):
    for k in range(6):
        try:
            with urllib.request.urlopen(B + u, timeout=30) as r: z = zipfile.ZipFile(io.BytesIO(r.read())); return pd.read_csv(z.open(z.namelist()[0]))
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except (OSError, http.client.HTTPException, zipfile.BadZipFile): pass
        time.sleep(.5 * 2 ** k)
    print("НЕ ВДАЛОСЯ", u, flush=True); return None
def one(n, ex):
    p = OUT / f"{n}.pkl"
    if p.exists(): return
    s = SYM[n]; mo = pd.period_range("2023-01", "2026-11", freq="M"); dd = pd.date_range("2024-01-01", "2026-12-26").strftime("%Y-%m-%d"); d12 = pd.date_range("2026-12-01", "2026-12-26").strftime("%Y-%m-%d")
    m = [x for x in ex.map(get, [f"daily/metrics/{s}/{s}-metrics-{x}.zip" for x in dd]) if x is not None]
    f = [x for x in ex.map(get, [f"monthly/fundingRate/{s}/{s}-fundingRate-{x}.zip" for x in mo]) if x is not None]
    pr = [x for x in ex.map(get, [f"monthly/premiumIndexKlines/{s}/15m/{s}-15m-{x}.zip" for x in mo] + [f"daily/premiumIndexKlines/{s}/15m/{s}-15m-{x}.zip" for x in d12]) if x is not None]
    m = pd.concat(m); m.index = pd.to_datetime(m.create_time); m = m.drop(columns=["create_time", "symbol"]).astype(float).sort_index(); m = m[~m.index.duplicated()].resample("15min", label="right", closed="right").last()
    f = pd.concat(f); f = pd.Series(f.last_funding_rate.astype(float).to_numpy(), index=pd.to_datetime(f.calc_time, unit="ms").dt.round("1min")).sort_index()
    pr = pd.concat(pr); pr = pd.Series(pr.close.astype(float).to_numpy(), index=pd.to_datetime(pr.open_time, unit="ms") + pd.Timedelta(minutes=15)).sort_index(); i = pr.index.union(m.index); i = i[~i.duplicated()]
    o = m.reindex(i); o["prem"] = pr[~pr.index.duplicated()].reindex(i); o["fund"] = f[~f.index.duplicated()].reindex(i, method="ffill"); o.to_pickle(p); print(n, len(o), list(o.columns), o.notna().mean().round(2).to_dict() if n == "BTC" else "", flush=True)
if __name__ == "__main__":
    with ThreadPoolExecutor(48) as ex:
        for n in SYM: one(n, ex)
