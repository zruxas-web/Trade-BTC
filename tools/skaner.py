#!/usr/bin/env python3
"""Погодинний сканер команди: BTC ZEC SOL XAU US100 на 1d 4h 1h 15m 5m (свічки ф'ючерсів OKX, лише закриті).

python3 tools/skaner.py            # нове з минулої перевірки або ТИХО (пам'ять: data/skan.json)
python3 tools/skaner.py --stan BTC # повна картина по всіх ТФ, пам'ять не чіпає
python3 tools/skaner.py --skilky   # скільки подій було б за останні свічки (частота)

Що шукає (докази: docs/tekhnika.md, docs/konspekt-hvyli.md):
  СИГНАЛ  хвиля 2 завершена: 5 хвиль + ABC, відкат 50-76.4%, усередині abc, закриття за b
  СИГНАЛ  пробиття наклонки на 4h (від 3 касань) або 1d
  УВАГА   підозра: хвиля 2 у зоні, підтвердження ще немає (15m і старші)
Дотик до наклонки чи рівня сам по собі на історії збитковий: іде лише в картину і як ЗБІГ до сигналу. 5m лише разом зі старшим ТФ.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
import numpy as np
from bektest import ryadky
from core import DATA, atr, ema, structure
from hvylya3 import kandydaty, ok_ctx, riven
from rynok import candles, fm
from tekhnika import syhnaly
SYMS, TFS, MEM = ["BTC", "ZEC", "SOL", "XAU", "US100"], ["1d", "4h", "1h", "15m", "5m"], DATA / "skan.json"
FRESH = {"1d": 1, "4h": 1, "1h": 2, "15m": 4, "5m": 12}                          # скільки останніх свічок вважати новими
UA, NM = {1: "ЛОНГ", -1: "ШОРТ"}, {1: "BOS вгору", 2: "CHoCH вгору", -1: "BOS вниз", -2: "CHoCH вниз", 0: "немає"}


def tm(t): return t.tz_localize("UTC").tz_convert(ZoneInfo("Europe/Copenhagen")).strftime("%d.%m %H:%M")


def hvyli(d, tf, allv=False):
    """Кандидати за конспектом: [(стадія, сторона, запис)]. Стадія: СИГНАЛ або УВАГА."""
    h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); N, Z = len(c), {}
    for k in (5, 4, 3):
        for z in kandydaty(h, l, c, k):
            if not ok_ctx(z) or z["r"] < .5: continue
            new = z["conf"] is not None and z["conf"] >= N - FRESH[tf]; zhde = z["conf"] is None and z["end"] == N - 1 and z["st"] == "йде хвиля 2"
            if allv or new or zhde: Z.setdefault((z["s"], z["i0"]), ("СИГНАЛ" if z["conf"] is not None else "УВАГА", z["s"], z))
    return list(Z.values())


def odyn(sym, tf):
    d = candles(sym, tf, 400 if tf == "1d" else 900); h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); N = len(c)
    st = structure(h, l, c); ev = np.flatnonzero(st["ev"]); T, now, a = syhnaly(h, l, c, stan=True); W = hvyli(d, tf); px, A = c[-1], a[-1]
    near = sorted((x for x in now if abs(x[2] - px) < 2 * A), key=lambda x: abs(x[2] - px))[:2]
    e = ema(c, 200)[-1]; j = ev[-1] if len(ev) else None
    row = f"{tf:>3}: {'вгору' if st['state'][-1] > 0 else 'вниз' if st['state'][-1] < 0 else 'неясно'}, {NM[int(st['ev'][j])] if j is not None else 'зламів немає'}" + (f" {tm(d.index[j])}" if j is not None else "") + f", {'вище' if px > e else 'нижче'} EMA200"
    row += "".join(f" | {n} {'знизу' if s == 1 else 'згори'} {fm(y)} ({abs(y - px) / A:.1f} ATR, дотиків {q})" for n, s, y, q, *_ in near)
    row += "".join(f" | хвиля 2 {UA[s]}: {'підтверджено' if g == 'СИГНАЛ' else 'в зоні'}, {z['r']:.0%}" for g, s, z in W)
    P = []
    for g, s, z in W:
        f = lambda x: fm(riven(z, x)); lo = s * z["lo"]
        t = f"{g} {sym} {tf} {UA[s]} | хвиля 2 {'завершена, закриття за b' if g == 'СИГНАЛ' else 'у зоні, чекаємо закриття за b'}{' ' + fm(s * z['b']) if z['b'] else ''} | хвиля 1 {f(0)} > {f(1)}, відкат {z['r']:.0%}, край {fm(lo)} | ціна {fm(px)}"
        if g == "СИГНАЛ":
            r = s * px - z["lo"] + .1 * A; stop = lo - s * .1 * A
            t += f" | стоп {fm(stop)} ({r / px:.2%}) | TP1 {f(1.618)} ({(s * riven(z, 1.618) - s * px) / r:.1f}R), TP2 {f(2.272)}"
        t += f" | скасування: за {f(.236)}" if g == "УВАГА" else ""
        P.append(dict(g=g, sym=sym, tf=tf, s=s, vid="хвиля", key=f"{sym} {tf} {s} {d.index[z['i0']]:%m%d%H%M} {g}", t=t))
    for i, v, s, y, stop, n in sorted(T, key=lambda x: (-x[0], -x[5])):
        if i < N - FRESH[tf]: continue
        r = (px - stop) * s; brk = v == "пробиття"; syg = brk and (tf == "1d" or tf == "4h" and n >= 3)      # 2 касання на 4h на історії збиткові
        if r <= 0 or any(p["vid"] == v and p["s"] == s for p in P): continue        # уже за стопом або та сама подія на сусідній лінії
        P.append(dict(g="СИГНАЛ" if syg else "ФОН", sym=sym, tf=tf, s=s, vid=v, q=r / px, key=f"{sym} {tf} {s} {v} {d.index[i]:%m%d%H%M}",
                      t=f"{'СИГНАЛ' if syg else 'ФОН'} {sym} {tf} {UA[s]} | {'пробиття наклонки' if brk else 'дотик: ' + v} {fm(y)} (дотиків {n}), свічка {tm(d.index[i])} | ціна {fm(px)} | стоп {fm(stop)} ({r / px:.2%}), 2R {fm(px + 2 * r * s)}"))
    return dict(sym=sym, tf=tf, row=row, P=P, px=px, side=int(st["state"][-1]), t=tm(d.index[-1] + (d.index[-1] - d.index[-2])))


def skilky(jobs):
    for sym, tf in jobs:
        d = candles(sym, tf, 400 if tf == "1d" else 900); dn = (d.index[-1] - d.index[0]).days or 1; W = hvyli(d, tf, True); T = syhnaly(*(d[x].to_numpy() for x in ("high", "low", "close")))
        cnt = {v: sum(x[1] == v for x in T) for v in ("наклонка", "рівень", "пробиття")}
        print(f"{sym:6}{tf:>4} {dn:4} дн. | хвиля 2 у зоні {len(W)}, підтверджено {sum(g == 'СИГНАЛ' for g, *_ in W)} | {cnt}")


def main():
    av = sys.argv[1:]; stan = "--stan" in av; syms = [x.upper() for x in av if not x.startswith("--")] or SYMS; jobs = [(s, t) for s in syms for t in TFS]
    if "--skilky" in av: return skilky(jobs)
    def safe(j):
        try: return odyn(*j)
        except (SystemExit, Exception) as e: return dict(sym=j[0], tf=j[1], row=f"{j[1]:>3}: НЕМАЄ ДАНИХ ({str(e)[:80]})", P=[], err=1, side=0)
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(safe, jobs))
    old = json.loads(MEM.read_text()) if MEM.exists() else {}; bad = sum("err" in r for r in R)
    for sym in syms:
        X = [r for r in R if r["sym"] == sym]; P = [p for r in X for p in r["P"]]; new = [p for p in P if p["key"] not in old and p["g"] != "ФОН"]
        big = [p for p in new if p["tf"] != "5m" or any(q["s"] == p["s"] and q["tf"] != "5m" and q["g"] != "ФОН" for q in P)]
        if not stan and not big: continue
        g = {s: [r["tf"] for r in X if r["side"] == s] for s in (1, -1)}
        print(f"\n=== {sym} | {next((r['t'] for r in X[::-1] if 't' in r), '?')} Копенгаген | вгору: {' '.join(g[1]) or 'немає'} | вниз: {' '.join(g[-1]) or 'немає'}", *(r["row"] for r in X), sep="\n")
        for p in (P if stan else big):
            print(p["t"])
            if not stan and p["g"] == "СИГНАЛ": print(ryadky(sym, p["tf"], "hvylya" if p["vid"] == "хвиля" else "naklonka", None, p.get("q")))
        if not stan:
            for s in {p["s"] for p in big}:
                z = {(q["tf"], q["vid"]) for q in P if q["s"] == s}
                if len(z) > 1: print(f"ЗБІГ {UA[s]}: " + ", ".join(f"{t} {v}" for t, v in sorted(z)))
            if len({p["s"] for p in big}) > 1: print("СУПЕРЕЧНІСТЬ: сигнали в різні боки, радити чекати")
    if not stan:
        N = [p for r in R for p in r["P"] if p["key"] not in old]; now = __import__("time").time()
        MEM.write_text(json.dumps({**{k: v for k, v in old.items() if now - v < 30 * 86400}, **{p["key"]: now for p in N}}))
        if not any(p["g"] != "ФОН" and p["tf"] != "5m" for p in N): print("ТИХО")
    if bad: print(f"УВАГА: без даних {bad} з {len(R)}")


if __name__ == "__main__":
    main()
