#!/usr/bin/env python3
"""5-хвилинна історія з публічного архіву Binance -> data/intraday/<ІНСТРУМЕНТ>.pkl (UTC, час відкриття)."""
import http.client, io, sys, time, zipfile, datetime as dt, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
OUT = Path(__file__).resolve().parent.parent / "data" / "intraday"; RAW = OUT / "raw"
B = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/"
SRC = {"BTC": ("futures/um", "BTCUSDT", (2023, 1)), "ONDO": ("futures/um", "ONDOUSDT", (2024, 1)),
       "HYPE": ("futures/um", "HYPEUSDT", (2025, 5)), "PEPE": ("futures/um", "1000PEPEUSDT", (2023, 5)),
       "XAU": ("futures/um", "XAUUSDT", (2025, 12)), "XAG": ("futures/um", "XAGUSDT", (2026, 1)),
       "NASDAQ": ("futures/um", "QQQUSDT", (2026, 4)), "EURUSD": ("spot", "EURUSDT", (2023, 1))}
# лише для навчання моделі
EXTRA = {k: ("spot" if k == "PAXG" else "futures/um", v, st) for k, v, st in [("ETH", "ETHUSDT", (2023, 1)), ("SOL", "SOLUSDT", (2023, 1)), ("XRP", "XRPUSDT", (2023, 1)), ("DOGE", "DOGEUSDT", (2023, 1)),
    ("LINK", "LINKUSDT", (2023, 1)), ("AVAX", "AVAXUSDT", (2023, 1)), ("SUI", "SUIUSDT", (2023, 5)), ("SHIB", "1000SHIBUSDT", (2023, 1)), ("WLD", "WLDUSDT", (2023, 7)), ("NEAR", "NEARUSDT", (2023, 1)),
    ("ENA", "ENAUSDT", (2024, 4)), ("WIF", "WIFUSDT", (2024, 1)), ("SPY", "SPYUSDT", (2026, 4)), ("TSLA", "TSLAUSDT", (2026, 1)), ("NVDA", "NVDAUSDT", (2026, 1)), ("XPT", "XPTUSDT", (2026, 1)),
    ("XPD", "XPDUSDT", (2026, 1)), ("GBPUSD", "GBPUSDT", (2023, 1)), ("PAXG", "PAXGUSDT", (2023, 1))]}
if "--extra" in sys.argv: SRC = EXTRA
if "--only" in sys.argv: SRC = {k: v for k, v in {**SRC, **EXTRA}.items() if k == sys.argv[-1]}
def get(u):
    f = RAW / u.rsplit("/", 1)[1]
    if u.startswith(B + "spot"): f = RAW / ("spot-" + f.name)
    if not f.exists():
        for k in range(5):
            try:
                with urllib.request.urlopen(u, timeout=60) as r: f.write_bytes(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return None
            except (OSError, http.client.HTTPException): pass
            time.sleep(1 + k)
        else: raise SystemExit("ПОМИЛКА завантаження " + u)
    with zipfile.ZipFile(f) as z: return z.read(z.namelist()[0])
def main():
    RAW.mkdir(parents=True, exist_ok=True); t = dt.datetime.now(dt.timezone.utc).date()
    for n, (k, s, (y, m)) in SRC.items():
        U = []
        while (y, m) < (t.year, t.month):
            U.append(f"{B}{k}/monthly/klines/{s}/5m/{s}-5m-{y}-{m:02d}.zip"); y, m = (y, m + 1) if m < 12 else (y + 1, 1)
        U += [f"{B}{k}/daily/klines/{s}/5m/{s}-5m-{t:%Y-%m}-{d:02d}.zip" for d in range(1, t.day)]
        with ThreadPoolExecutor(12) as ex: P = list(ex.map(get, U))
        fr = [pd.read_csv(io.BytesIO(p), header=None, skiprows=int(p[:9] == b"open_time"), usecols=[0, 1, 2, 3, 4, 5, 9],
                          names=["t", "open", "high", "low", "close", "volume", "tb"]) for p in P if p]
        if not fr: print(n, "немає даних"); continue
        d = pd.concat(fr); d["t"] = d.t.where(d.t < 10**14, d.t // 1000)
        d = d.drop_duplicates("t").sort_values("t"); d.index = pd.to_datetime(d.pop("t"), unit="ms")
        d.to_pickle(OUT / f"{n}.pkl")
        g = d.index.to_series().diff().dropna()
        print(n, len(d), d.index[0], d.index[-1], "пропусків", int((g > g.mode()[0]).sum()), "ATR5m%", round(((d.high - d.low) / d.close).mean() * 100, 3), flush=True)
if __name__ == "__main__": main()
