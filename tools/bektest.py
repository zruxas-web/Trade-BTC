#!/usr/bin/env python3
"""Вінрейт сигналу: скільки з таких самих входів у минулому взяли тейк раніше за стоп. Рядки для Telegram.

python3 tools/bektest.py OKB 4h inv           # inv | inv2 (після закріплення) | naklonka | hvylya
python3 tools/bektest.py --hrupy              # перерахувати групи (docs/bektest.json), потрібен data/arh

Правила входу ті самі, що в tools/inv.py і tools/skaner.py. Вхід: відкриття наступної свічки. Стоп і тейк в одній свічці = стоп.
Угода триває, доки не візьме тейк або стоп; невирішені не рахуємо. Обидва боки разом. Кореляцію в минулому монети не перевіряємо.
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from core import DATA, atr
FILE = DATA.parent / "docs" / "bektest.json"; BARS = {"5m": 4000, "15m": 4000, "1h": 6000, "4h": 6000, "1d": 1500}; SEC = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
COST = .0015


def istoriya(sym, tf):
    """Довга історія OKX паралельно, лише закриті свічки."""
    from rynok import BAR, get
    u = f"https://www.okx.com/api/v5/market/history-candles?instId={sym}-USDT-SWAP&bar={BAR[tf]}&limit=100&after="; now = int(time.time()); step = SEC[tf] * 100; now = (now // SEC[tf] + 1) * SEC[tf]
    with ThreadPoolExecutor(6) as ex: R = [r for x in ex.map(lambda k: get(u + str((now - k * step) * 1000)), range(BARS[tf] // 100)) for r in x if r[8] == "1"]
    if not R: raise SystemExit("немає історії")
    d = pd.DataFrame([[float(v) for v in r[1:5]] for r in R], columns=["open", "high", "low", "close"], index=pd.to_datetime([int(r[0]) for r in R], unit="ms")); return d[~d.index.duplicated()].sort_index()


def vhody(vid, d, D, tf):
    """{(бар сигналу, бік): (стоп, тейк або None, k)}; тейк None: k ризиків від входу."""
    h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); N = len(c); out = {}
    if vid in ("inv", "inv2"):
        from inv import inv
        E, _, a, _ = inv(h, l, c); tr = np.sign(D.close - D.close.ewm(span=50).mean()); tr.index += pd.Timedelta(days=1); tr = tr.reindex(d.index + pd.Timedelta(seconds=SEC[tf]), method="ffill").to_numpy()
        for e in E:
            i, s, y = e["i"], e["s"], e["y"]; j = i + (vid == "inv2")
            if e["vid"] != "пробій" or e["n"] < 3 or i < 30 or j >= N - 2 or tr[i] != s or (c[j] - y) * s <= 0: continue
            out[j, s] = ((l[i - 5:i + 1].min() - .1 * a[i]) if s == 1 else (h[i - 5:i + 1].max() + .1 * a[i]), None, 3)
    elif vid == "naklonka":
        from tekhnika import syhnaly
        for i, v, s, y, stop, n in sorted(syhnaly(h, l, c), key=lambda x: x[5]):
            if v == "пробиття" and i < N - 2 and (tf != "4h" or n >= 3): out[i, s] = (stop, None, 2)
    else:
        from hvylya3 import kandydaty, ok_ctx, riven
        a = atr(h, l, c)
        for k in (3, 4, 5):
            for z in kandydaty(h, l, c, k):
                if ok_ctx(z) and z["r"] >= .5 and z["conf"] is not None and z["conf"] < N - 2: i, s = z["conf"], z["s"]; out[i, s] = (s * (z["lo"] - .1 * a[i]), riven(z, 1.618), None)
    return out


def pidsumok(vid, d, D, tf):
    """[(тейк узято, дійшли до 1:1, R)] по всіх вирішених входах."""
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close")); V = {1: (o, h, l), -1: (-o, -l, -h)}; f = lambda w: int(w.argmax()) if w.any() else 10**9; R = []
    for (i, s), (st, tp, k) in vhody(vid, d, D, tf).items():
        O, H, L = V[s]; e, j = O[i + 1], i + 1; r = e - st * s
        if not .001 * abs(e) < r < .4 * abs(e): continue
        t = tp * s if tp is not None else e + k * r
        if t <= e: continue
        q = f(L[j:] <= st * s); g = lambda x: f(H[j:] >= x); w, w1 = g(t), g(e + r)
        if min(w, q) == 10**9: continue
        R.append((w < q, w1 < q, ((t - e) / r if w < q else -1) - COST * abs(e) / r))
    return R


def zvit(R): return dict(n=len(R), teik=round(100 * np.mean([x[0] for x in R])), odyn=round(100 * np.mean([x[1] for x in R])), R=round(float(np.mean([x[2] for x in R])), 2)) if R else dict(n=0)


NAZVY = {"inv": "тейк 1:3", "inv2": "тейк 1:3", "naklonka": "тейк 1:2", "hvylya": "TP1"}


def ryadky(sym, tf, vid, hrupa=None, ryzyk=None):
    """Два-три рядки: ця монета, група схожих, межа беззбитковості. ryzyk: відстань до стопа в частках ціни."""
    nm = NAZVY[vid]; out = []
    try:
        d = istoriya(sym, tf); D = istoriya(sym, "1d") if vid in ("inv", "inv2") else None; z = zvit(pidsumok(vid, d, D, tf))
        out.append(f"📊 Вінрейт {sym} {tf} ({nm}): " + (f"{z['teik']}%, {round(z['teik'] * z['n'] / 100)} із {z['n']} входів з {d.index[0]:%m.%Y}." + (" Мало, не показово." if z["n"] < 20 else "") if z["n"] else f"з {d.index[0]:%m.%Y} таких входів не було."))
    except (SystemExit, Exception) as e: out.append(f"Бек-тест {sym} не вийшов: {str(e)[:60]}")
    G = json.loads(FILE.read_text()) if FILE.exists() else {}; g = G.get(hrupa or f"{vid} {tf}")
    if g and g["n"]:
        k = {"inv": 3, "inv2": 3, "naklonka": 2}.get(vid); be = round(100 * (1 + COST / ryzyk) / (k + 1)) if k and ryzyk else None
        out.append(f"📊 {g['hto']}: {g['teik']}% з {g['n']} входів" + (f", у нуль виходить від {be}%." if be else f", у середньому {g['R']:+.2f}R.") + f" До 1:1 дійшли {g['odyn']}%.")
    return "\n".join(out)


def hrupy():
    from multiprocessing import Pool
    A = {"open": "first", "high": "max", "low": "min", "close": "last"}; M9 = ["ADA", "BTC", "DOGE", "ETH", "LINK", "LTC", "SOL", "XRP", "ZEC"]
    J = [(v, t, s) for v, t in (("inv", "4h"), ("inv2", "4h")) for s in ("BTC", "ETH", "SOL")] + [(v, t, s) for v, t in (("naklonka", "4h"), ("naklonka", "1d"), ("hvylya", "15m"), ("hvylya", "1h"), ("hvylya", "4h")) for s in M9]
    with Pool(4) as p: X = p.starmap(odna, J, 1)
    G = {}
    for (v, t, s), R in zip(J, X): G.setdefault(f"{v} {t}", []).extend(R)
    G = {k: dict(zvit(R), hto="BTC, ETH, SOL з 2023" if k.startswith("inv") else "9 криптомонет з 2023") for k, R in G.items()}
    F = [pd.read_pickle(DATA / "arh" / f) for f in ("_inv4.pkl", "_inv4b.pkl")]
    if all("w3" in f for f in F):
        R = pd.concat(F); st = (R.time - pd.to_timedelta(R.dniv, unit="D")).groupby(R.sym).min(); fr = (R.dniv <= 90) & (R.sym.map(st) > pd.Timestamp("2024-12-05"))
        ok = (R.vid == "закріплення") & (R.ob >= 3e6) & (R.n >= 3) & (R[["k5", "k15"]].max(axis=1) <= .7) & R.trend.astype(bool) & R.w3.notna()
        for k, x, hto in (("nekor 4h", R[ok & ~fr & (R.tf == "4h")], "Некорельовані монети"), ("nekor 1h", R[ok & fr & (R.tf == "1h")], "Нові некорельовані монети")):
            G[k] = dict(n=len(x), teik=round(100 * x.w3.mean()), odyn=round(100 * x.w1.mean()), R=round(float((x.w3 * 4 - 1 - COST / x.q).mean()), 2), hto=hto)
            v = [round(100 * x[x.sym.isin(set(f.sym))].w3.mean()) for f in F]                 # вибірки з різних монет
            if abs(v[0] - v[1]) > 5: G[k]["hto"] += f" (дві вибірки: {v[0]}% і {v[1]}%)"
    FILE.write_text(json.dumps(G, ensure_ascii=False, indent=1)); print(FILE.read_text())


def odna(v, t, s):
    A = {"open": "first", "high": "max", "low": "min", "close": "last"}; b = pd.read_pickle(DATA / "arh" / f"{s}.pkl"); f = lambda x: b.resample(x).agg(A).dropna()
    return pidsumok(v, f({"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}[t]), f("1D"), t)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--hrupy"]: hrupy()
    else: print(ryadky(a[0].upper(), a[1], a[2], a[3] if len(a) > 3 else None, .05))
