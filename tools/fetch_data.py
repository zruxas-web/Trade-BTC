#!/usr/bin/env python3
"""Завантажує історію з офіційного публічного архіву Binance: BTCUSDT perpetual,
або ASSET=xau (XAUUSDT perpetual, з 12.2025), або ASSET=paxg (PAXGUSDT спот, з 08.2020).

Результат: data/klines_{1h,4h,1d}.csv.gz, data/funding.csv.gz, data/oi.csv.gz (30 днів) (час у UTC, час ВІДКРИТТЯ свічки).
Повторний запуск докачує лише відсутні файли (кеш у data/raw).
"""
import io, sys, zipfile, datetime as dt, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from core import ASSET, DATA

SYM, KIND, START = {"btc": ("BTCUSDT", "futures/um", (2020, 1)), "xau": ("XAUUSDT", "futures/um", (2025, 12)),
                    "paxg": ("PAXGUSDT", "spot", (2020, 8))}[ASSET]
BASE = f"https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/{KIND}"
RAW = DATA / "raw"
K = ["open_time", "open", "high", "low", "close", "volume", "close_time",
     "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def get(url):
    f = RAW / url.rsplit("/", 1)[1]
    if not f.exists():
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None          # файл ще не опублікований
            raise
        f.write_bytes(body)
    with zipfile.ZipFile(f) as z:
        return z.read(z.namelist()[0])


def months():
    t = dt.datetime.now(dt.timezone.utc).date()
    y, m = START
    while (y, m) < (t.year, t.month):
        yield f"{y}-{m:02d}"
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.timezone.utc).date()
    days = [f"{today:%Y-%m}-{d:02d}" for d in range(1, today.day)]
    last = today.replace(day=1) - dt.timedelta(days=1)          # місячний файл виходить із запізненням: тоді беремо щоденні
    prev = [f"{last:%Y-%m}-{d:02d}" for d in range(1, last.day + 1)]
    with ThreadPoolExecutor(12) as ex:
        for tf in ("1h", "4h", "1d"):
            urls = [f"{BASE}/monthly/klines/{SYM}/{tf}/{SYM}-{tf}-{m}.zip" for m in months()]
            urls += [f"{BASE}/daily/klines/{SYM}/{tf}/{SYM}-{tf}-{d}.zip" for d in days]
            parts = list(ex.map(get, urls))
            if parts[len(list(months())) - 1] is None:
                more = [f"{BASE}/daily/klines/{SYM}/{tf}/{SYM}-{tf}-{d}.zip" for d in prev]
                urls, parts = urls + more, parts + list(ex.map(get, more))
            miss = [u.rsplit('/', 1)[1] for u, p in zip(urls, parts) if p is None]
            fr = []
            for p in parts:
                if p is None:
                    continue
                hdr = 0 if p[:9] == b"open_time" else None
                fr.append(pd.read_csv(io.BytesIO(p), header=hdr, names=K))
            d = pd.concat(fr).drop_duplicates("open_time").sort_values("open_time")
            d.insert(0, "time", pd.to_datetime(d.open_time.where(d.open_time < 10**14, d.open_time // 1000), unit="ms"))   # спот з 2025 у мкс
            d = d[["time", "open", "high", "low", "close", "volume", "taker_buy_base"]]
            d.to_csv(DATA / f"klines_{tf}.csv.gz", index=False)
            step = d.time.diff().dropna()
            print(tf, len(d), d.time.min(), "->", d.time.max(),
                  "| пропуски:", int((step > step.mode()[0]).sum()), "| немає файлів:", miss)
        if KIND == "spot":
            return
        parts = ex.map(get, [f"{BASE}/monthly/fundingRate/{SYM}/{SYM}-fundingRate-{m}.zip" for m in months()])
        f = pd.concat([pd.read_csv(io.BytesIO(p)) for p in parts if p])
        f["time"] = pd.to_datetime(f.calc_time, unit="ms").dt.round("s")
        f = f[["time", "last_funding_rate"]].rename(columns={"last_funding_rate": "rate"}).sort_values("time")
        f.to_csv(DATA / "funding.csv.gz", index=False)
        print("funding", len(f), f.time.min(), "->", f.time.max())
        ds = [today - dt.timedelta(days=k) for k in range(30, 0, -1)]
        parts = ex.map(get, [f"{BASE}/daily/metrics/{SYM}/{SYM}-metrics-{x}.zip" for x in ds])
        m = pd.concat([pd.read_csv(io.BytesIO(p)) for p in parts if p]).sort_values("create_time")
        m.to_csv(DATA / "oi.csv.gz", index=False)
        print("open interest", len(m), m.create_time.min(), "->", m.create_time.max())


if __name__ == "__main__":
    sys.exit(main())
