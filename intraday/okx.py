"""15m свічки OKX (безстрокові) з кешем: лише ЗАКРИТІ бари. Той самий формат, що в архіву Binance."""
import json, time, urllib.request, urllib.error, http.client, sys
import pandas as pd
from engine import DIR, CRYPTO
def _get(u):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r: j = json.load(r)
            if j.get("code") == "0": return j["data"]
        except (OSError, http.client.HTTPException, ValueError): pass
        time.sleep(1 + k)
    raise RuntimeError("OKX не відповідає")
def candles(n, days=150):
    p = DIR / "okx" / f"{n}.pkl"; p.parent.mkdir(parents=True, exist_ok=True); start = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=days)
    old = pd.read_pickle(p) if p.exists() else None
    if old is not None and old.index[0] <= start + pd.Timedelta(days=1): start = old.index[-1]
    else: old = None
    rows, after = [], ""
    while True:
        ep = "history-candles" if after else "candles"
        b = _get(f"https://www.okx.com/api/v5/market/{ep}?instId={n}-USDT-SWAP&bar=15m&limit={100 if after else 300}" + (f"&after={after}" if after else ""))
        rows += [x for x in b if x[8] == "1"]
        if not b or pd.Timestamp(int(b[-1][0]), unit="ms") <= start: break
        after = b[-1][0]; time.sleep(.11)
    d = pd.DataFrame([[float(v) for v in x[1:6]] for x in rows], index=pd.to_datetime([int(x[0]) for x in rows], unit="ms"), columns=["open", "high", "low", "close", "volume"]); d["tb"] = 0.
    d = pd.concat([x for x in (old, d) if x is not None]); d = d[~d.index.duplicated(keep="last")].sort_index(); d.to_pickle(p); return d
if __name__ == "__main__":
    for n in sys.argv[2:] or CRYPTO:
        d = candles(n, int(sys.argv[1])); print(n, len(d), d.index[0], d.index[-1], "пропусків", int((d.index.to_series().diff() > pd.Timedelta(minutes=15)).sum()), flush=True)
