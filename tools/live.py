#!/usr/bin/env python3
"""Свіжі свічки ф'ючерса з OKX (публічні дані, без ключа): datetime;open;high;low;close, UTC.

ASSET=xau python3 tools/live.py 1h 72 | ASSET=xau python3 tools/monitor.py
ASSET=xau python3 tools/live.py 4h 24 > data/xau/live_4h.csv
"""
import json, sys, time, urllib.request
import datetime as dt
from core import ASSET

INST = {"btc": "BTC-USDT-SWAP", "xau": "XAU-USDT-SWAP"}


def main():
    if ASSET not in INST or len(sys.argv) != 3 or sys.argv[1] not in ("1h", "4h"):
        raise SystemExit("Запуск: ASSET=xau python3 tools/live.py 1h|4h КІЛЬКІСТЬ(до 300)")
    url = f"https://www.okx.com/api/v5/market/candles?instId={INST[ASSET]}&bar={sys.argv[1].upper()}&limit={min(int(sys.argv[2]), 300)}"
    err = ""
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
                j = json.load(r)
            if j.get("code") == "0" and j.get("data"):
                break
            err = f"{j.get('code')} {j.get('msg')}"
        except Exception as e:
            err = str(e)
        time.sleep(2 * (k + 1))
    else:
        raise SystemExit(f"ПОМИЛКА OKX: {err}")
    print("datetime;open;high;low;close")
    for r in j["data"]:
        t = dt.datetime.fromtimestamp(int(r[0]) / 1000, dt.timezone.utc)
        print(f"{t:%Y-%m-%d %H:%M:%S};" + ";".join(r[1:5]))


if __name__ == "__main__":
    main()
