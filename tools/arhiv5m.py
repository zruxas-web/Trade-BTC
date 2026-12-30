#!/usr/bin/env python3
"""Історія 5m (Binance USD-M, місячні архіви) для перевірки хвиль: data/arh/<SYM>.pkl. python3 tools/arhiv5m.py"""
import io, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from core import DATA
B = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly/klines"
SYMS = {"BTC": "2023-01", "ZEC": "2023-01", "SOL": "2023-01", "XAU": "2025-12", "QQQ": "2026-04"}


def one(a):
    s, m = a
    try:
        with urllib.request.urlopen(f"{B}/{s}USDT/5m/{s}USDT-5m-{m}.zip", timeout=60) as r: z = zipfile.ZipFile(io.BytesIO(r.read()))
    except urllib.error.HTTPError as e:
        if e.code in (403, 404): return None
        raise
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), low_memory=False)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    d.index = pd.to_datetime(d.pop(0).astype("int64"), unit="ms"); d.columns = ["open", "high", "low", "close", "volume"]
    return d


if __name__ == "__main__":
    (DATA / "arh").mkdir(parents=True, exist_ok=True); now = pd.Timestamp.now().strftime("%Y-%m")
    with ThreadPoolExecutor(16) as ex:
        for s, a in SYMS.items():
            ms = [f"{p}" for p in pd.period_range(a, now, freq="M")]
            d = pd.concat([x for x in ex.map(one, [(s, m) for m in ms]) if x is not None]).sort_index()
            d.to_pickle(DATA / "arh" / f"{s}.pkl")
            print(s, len(d), d.index[0], d.index[-1], "пропусків", int((d.index.to_series().diff() > pd.Timedelta("5min")).sum()), flush=True)
