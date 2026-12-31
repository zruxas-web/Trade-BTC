#!/usr/bin/env python3
"""Запасні свічки BTC, коли Twelve Data не відповідає: Binance spot (ті самі числа), формат tools/monitor.py.
python3 tools/btc1h.py 1h 4 | python3 tools/monitor.py      # або 4h 14 > data/live_4h.csv"""
import json, sys, urllib.request
from datetime import datetime, timezone
tf, n = (sys.argv[1:] + ["1h", "4"][len(sys.argv) - 1:])[:2]
with urllib.request.urlopen(f"https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval={tf}&limit={n}", timeout=20) as r: K = json.load(r)
print("datetime;open;high;low;close", *(f"{datetime.fromtimestamp(k[0] / 1000, timezone.utc):%Y-%m-%d %H:%M:%S};" + ";".join(str(round(float(x), 2)) for x in k[1:5]) for k in K[::-1]), sep="\n")
