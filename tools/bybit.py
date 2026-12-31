#!/usr/bin/env python3
"""Список монет Bybit (USDT-ф'ючерси) для INV: data/bybit.txt, рядки «монета дата_першого_дня». Оновлюється сам раз на добу з tools/inv.py.

Джерело: відкритий архів public.bybit.com. Живе API Bybit (api.bybit.com) не пускає сервер через країну, тому живі свічки беремо з OKX,
але лише для монет, якими вчора реально торгували на Bybit і ціна яких там збігається (до 3%): так однакова назва не виявиться іншою монетою.
python3 tools/bybit.py
"""
import re, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from core import DATA
from rynok import get
INSHI = {"PUMPFUN": "PUMP", "RAYDIUM": "RAY", "LUNA2": "LUNA"}                                # інша назва на Bybit; ціну все одно звіряємо
U, FILE = "https://public.bybit.com/trading/", DATA / "bybit.txt"


def net(u, r=None):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes=0-{r}"} if r else {})}), timeout=20) as f: return f.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return b""
        except Exception: pass
        time.sleep(1 + 2 * k)
    raise OSError("архів не відповів")


def onovyty():
    t = pd.Timestamp.now("UTC").tz_localize(None); old = dict(x.split() for x in FILE.read_text().splitlines()) if FILE.exists() else {}
    try: L = net(U)
    except OSError as e: raise SystemExit(f"ПОМИЛКА Bybit: {e}")
    N = re.findall(r'href="([A-Z0-9]+)USDT/"', L.decode()); O = {x["instId"][:-10] for x in get("https://www.okx.com/api/v5/public/instruments?instType=SWAP") if x["settleCcy"] == "USDT" and x["instCategory"] == "1" and x["state"] == "live"}
    J = {}
    for n in N:                                                      # 1000PEPE на Bybit = PEPE на OKX
        m = re.match(r"^(10{3,})([A-Z].*)$", n); b, k = (m[2], int(m[1])) if m and n not in O else (INSHI.get(n, n), 1)
        if b in O and n not in INSHI.values() and (b not in J or k == 1): J[b] = (n, k)
    def f(b):
        n, k = J[b]
        try: Z = re.findall(rf'href="{n}USDT(\d{{4}}-\d\d-\d\d)\.csv\.gz"', net(f"{U}{n}USDT/").decode())
        except OSError as e: return b, old.get(b), f"збій: {e}"
        if not Z or pd.Timestamp(Z[-1]) < t.normalize() - pd.Timedelta(days=2): return b, None, "не торгується"
        try:
            x = zlib.decompressobj(31).decompress(net(f"{U}{n}USDT/{n}USDT{Z[-1]}.csv.gz", 4000)).decode().split("\n"); h = x[0].split(","); q = x[1].split(","); p, s = float(q[h.index("price")]) / k, int(float(q[h.index("timestamp")]))
            c = get(f"https://www.okx.com/api/v5/market/history-candles?instId={b}-USDT-SWAP&bar=5m&limit=1&after={(s // 300 + 1) * 300000}")
            return (b, Z[0], None) if c and abs(p / float(c[0][1]) - 1) < .03 else (b, None, "ціна інша")
        except (SystemExit, Exception) as e: return b, old.get(b), f"збій: {str(e)[:40]}"        # збій зв'язку не викидає монету, яку вчора вже звірено
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(f, J))
    ok = [(b, d) for b, d, w in R if d]
    if len(ok) < 50: raise SystemExit(f"ПОМИЛКА: лише {len(ok)} монет, старий список не чіпаю")
    FILE.write_text("\n".join(f"{b} {d}" for b, d in sorted(ok)) + "\n"); return len(N), len(O), len(ok), [(b, w) for b, d, w in R if not d]


def spysok():
    if not FILE.exists() or time.time() - FILE.stat().st_mtime > 20 * 3600:
        try: onovyty()
        except SystemExit as e: print(e)
    return dict(x.split() for x in FILE.read_text().splitlines()) if FILE.exists() else {}


if __name__ == "__main__":
    a, b, c, W = onovyty(); print(f"на Bybit за весь час {a} назв, криптомонет на OKX {b}, спільних і звірених {c}"); print("відкинуто:", W)
