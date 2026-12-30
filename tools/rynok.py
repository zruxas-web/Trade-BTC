#!/usr/bin/env python3
"""Живий ринок для агентів: свічки ф'ючерсів OKX, повороти, варіанти хвиль, ліквідність, імбаланси.

python3 tools/rynok.py BTC 5m 15m 1h 4h      # звіт (лише закриті свічки)
Інструменти: BTC ZEC SOL XAU US100 XAG та інші монети OKX. TF: 5m 15m 1h 4h 1d.
Свічки зберігаються в data/live/<SYM>_<tf>.csv: ними користується grafik.py.
"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from core import DATA, atr, ema, rsi, adx, structure
from hvyli import zigzag, rozmitky, fractals, imbalansy

BAR = {"5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1Dutc", "1w": "1Wutc"}
FOND = {"XAU", "XAG", "US100", "QQQ"}


def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
                j = json.load(r)
            if j.get("code") == "0": return j["data"]
            err = f"{j.get('code')} {j.get('msg')}"
        except Exception as e: err = str(e)
        time.sleep(1 + k)
    raise SystemExit(f"ПОМИЛКА OKX: {err}")


def candles(sym, tf, n=600):
    u = f"https://www.okx.com/api/v5/market/%s?instId={sym}-USDT-SWAP&bar={BAR[tf]}&limit=%d%s"
    rows = get(u % ("candles", 300, ""))
    while len(rows) < n:
        b = get(u % ("history-candles", 100, f"&after={rows[-1][0]}"))
        if not b: break
        rows += b
    rows = [r for r in rows if r[8] == "1"]
    d = pd.DataFrame([[float(v) for v in r[1:6]] for r in rows], columns=["open", "high", "low", "close", "volume"],
                     index=pd.to_datetime([int(r[0]) for r in rows], unit="ms").rename("time"))
    d = d[~d.index.duplicated()].sort_index()
    (DATA / "live").mkdir(parents=True, exist_ok=True); d.to_csv(DATA / "live" / f"{sym}_{tf}.csv")
    return d


def fm(x): return f"{x:,.0f}" if x >= 10000 else f"{x:,.1f}" if x >= 1000 else f"{x:.2f}" if x >= 10 else f"{x:.5f}"


def zvit(sym, tf, d):
    h, l, c = (d[k].to_numpy() for k in ("high", "low", "close")); t = d.index; a = atr(h, l, c); A = a[-1]; px = c[-1]
    tm = lambda i: t[i].strftime("%d.%m %H:%M"); e50, e200 = ema(c, 50)[-1], ema(c, 200)[-1]
    o = [f"\n=== {sym} {tf} | закриття {fm(px)} о {t[-1] + (t[-1] - t[-2]):%d.%m %H:%M} UTC | ATR {fm(A)} ({A / px:.2%}) | RSI {rsi(c)[-1]:.0f} | ADX {adx(h, l, c)[-1]:.0f} | EMA50 {fm(e50)} EMA200 {fm(e200)} | свічок {len(d)}"]
    s = structure(h, l, c); nm = {1: "BOS вгору", 2: "CHoCH вгору", -1: "BOS вниз", -2: "CHoCH вниз"}
    o.append("СТРУКТУРА: " + "; ".join(f"{tm(i)} {nm[s['ev'][i]]} через {fm(s['lvl'][i])}" for i in np.flatnonzero(s["ev"])[-4:]))
    for k, name in ((2, "дрібний"), (4, "середній"), (8, "великий")):
        piv, last = zigzag(h, l, a, k)
        if len(piv) < 3: continue
        o.append(f"ПОВОРОТИ {name} (k={k}): " + " > ".join(f"{'В' if p[2] == 1 else 'Н'} {fm(p[1])} ({tm(p[0])})" for p in piv[-9:]) + f" > зараз {'макс' if last[2] == 1 else 'мін'} {fm(last[1])} ({tm(last[0])})")
        for r in rozmitky(piv, last, px):
            o.append(f"  варіант {'ВГОРУ' if r['side'] == 1 else 'ВНИЗ'}: {r['name']}: " + " ".join(f"{j}={fm(p[1])}[{tm(p[0])}]" for j, p in enumerate(r["pts"])) + f" | хвиля 2 = {r['r2']:.0%} хвилі 1")
    fh, fl = fractals(h), fractals(-l)
    up = sorted((h[i], i) for i in fh if h[i + 1:].max(initial=0) < h[i]); dn = sorted(((l[i], i) for i in fl if l[i + 1:].min(initial=np.inf) > l[i]), reverse=True)
    for name, xs in (("ЛІКВІДНІСТЬ ВИЩЕ", up), ("ЛІКВІДНІСТЬ НИЖЧЕ", dn)):
        g = []
        for p, i in xs:                                         # рівні ближче 0.25 ATR = скупчення стопів
            if g and abs(p - g[-1][0]) < .25 * A: g[-1][2] += 1
            else: g.append([p, i, 1])
        o.append(f"{name}: " + ("; ".join(f"{fm(p)} ({tm(i)}{', рівні x' + str(n) if n > 1 else ''}, {abs(p - px) / A:.1f} ATR)" for p, i, n in g[:5]) or "немає в цьому вікні"))
    F = sorted(imbalansy(h, l, a), key=lambda f: abs((f[1] + f[2]) / 2 - px))[:6]
    o.append("ІМБАЛАНСИ незаповнені: " + ("; ".join(f"{'бичачий' if s == 1 else 'ведмежий'} {fm(x)}-{fm(y)} ({tm(i)}, заповнено {r:.0f}%)" for s, x, y, i, r in F) or "немає"))
    return "\n".join(o)


def main():
    sym, tfs = sys.argv[1].upper(), sys.argv[2:] or ["5m", "15m", "1h", "4h"]
    with ThreadPoolExecutor(4) as ex: D = dict(zip(tfs, ex.map(lambda tf: candles(sym, tf), tfs)))
    print(f"{sym} OKX ф'ючерс. Час UTC. В = вершина, Н = низ.", *(zvit(sym, tf, D[tf]) for tf in tfs), sep="\n")
    x = D.get("1h", next(iter(D.values()))); g = x.groupby(x.index.date).agg({"high": "max", "low": "min"})
    today = pd.Timestamp.now("UTC").date()
    for name, day in (("ВЧОРА", today - pd.Timedelta(days=1)), ("СЬОГОДНІ (UTC)", today)):
        print(f"{name} {day:%d.%m}: " + (f"макс {fm(g.high[day])}, мін {fm(g.low[day])}" if day in g.index else "закритих свічок ще немає"))
    if sym in FOND: print("УВАГА: ф'ючерс торгується цілодобово, а базовий ринок ні. Поза його годинами рухи тонкі, рівні біржі/брокера трохи інші.")


if __name__ == "__main__":
    main()
