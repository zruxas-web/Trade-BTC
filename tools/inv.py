#!/usr/bin/env python3
"""INV: рівні за конспектом користувача (docs/konspekt-inv.md). Усе причинне: лише закриті свічки.

python3 tools/inv.py BTC [1w 1d 4h 1h]    # живі рівні, фаза, запас ходу, події останніх свічок (OKX)
Рівень: основа + підтвердження (2 точки в межах 0.35 ATR, один закол дозволено) АБО край сильного руху (1 точка).
Видаляємо: пробитий в обидва боки, або другий закол, поки дотиків менше 4. Після пробою рівень стає дзеркальним.
Події: пробій / відбій / ЛП (хибний пробій і повернення) / дзеркало (повернення до пробитого рівня з іншого боку).
"""
import sys
import numpy as np
from core import atr
from hvyli import zigzag
K, TOL, NEAR, BRK, STRONG, LIFE = 3, .35, .2, .25, 5, 500


def faza(h, l, c, a, i, n=12):
    """1 накопичення (12 свічок у коридорі до 3.5 ATR), 2 реалізація (за 10 свічок пройдено 3+ ATR), 0 інше."""
    if i < n: return 0
    if h[i - n + 1:i + 1].max() - l[i - n + 1:i + 1].min() <= 3.5 * a[i]: return 1
    return 2 if abs(c[i] - c[i - 10]) >= 3 * a[i] else 0


def inv(h, l, c, k=K):
    """(події, рівні зараз, atr). Подія: dict(i, vid, s, y, stop, n, typ, faz, vprytul, zakol)."""
    a = atr(h, l, c); P, _ = zigzag(h, l, a, k); N = len(c); C, ev, q = [], [], 0          # C: кандидати і рівні
    h, l, c, A = h.tolist(), l.tolist(), c.tolist(), a.tolist(); H, L, X = map(np.array, (h, l, c))
    for i in range(1, N):
        at = A[i]
        while q < len(P) and P[q][3] <= i:
            b, y, t, _ = P[q]; q += 1; hit = False
            for g in C:
                if g["b"] != b and abs(g["y"] - y) <= TOL * at:                            # підтвердження того самого рівня
                    g["n"] += 1; g["last"] = i; g["typ"] = g["typ"] or "2 точки"; hit = True
                    if g["n"] >= 4: g["y"] = (g["y"] * (g["n"] - 1) + y) / g["n"]              # багато дотиків: там, де найбільше відскоків
                    break
            if not hit: C.append(dict(y=y, n=1, b=b, last=i, typ="", side=1 if c[i] > y else -1, far=False, z=0, cr=0, t=t, out=0, ret=False))
        for g in C:
            y, s = g["y"], g["side"]; dist = (c[i] - y) * s
            if not g["typ"]:
                if i - g["b"] <= 12 and abs(c[i] - y) >= STRONG * at: g["typ"] = "край руху"; g["last"] = i
                elif g["n"] == 1:
                    if dist < -BRK * at: g["cr"] = 9
                    continue
            ext = ((l[i] if s == 1 else h[i]) - y) * s
            if dist < -BRK * at:                                                          # закрились за рівнем: пробій
                if not g["cr"]:
                    ev.append(dict(i=i, vid="пробій", s=-s, y=y, stop=y + s * at, n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=abs(c[i - 1] - y) < NEAR * A[i - 1], zakol=g["z"]))
                g["side"] = -s; g["cr"] += 1; g["out"] = i; g["far"] = False; g["ret"] = True; g["last"] = i
            elif ext < -NEAR * at and dist > 0:                                            # закол: тінь за рівнем, закриття назад
                if g["far"]:
                    g["z"] += 1; g["n"] += 1; g["last"] = i
                    ev.append(dict(i=i, vid="ЛП", s=s, y=y, stop=(l[i] - .3 * at) if s == 1 else (h[i] + .3 * at), n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=False, zakol=g["z"])); g["far"] = False
            elif ext <= NEAR * at and dist > 0:
                if g["far"]:
                    g["n"] += 1; g["last"] = i
                    ev.append(dict(i=i, vid="дзеркало" if g["ret"] else "відбій", s=s, y=y, stop=y - s * .7 * at, n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=False, zakol=g["z"])); g["far"] = False; g["ret"] = False
            elif ext > 1.5 * at: g["far"] = True
        C = [g for g in C if g["cr"] < 2 and i - g["last"] < LIFE and not (g["z"] > 1 and g["n"] < 4)]
    return ev, [g for g in C if g["typ"]], a, [g for g in C if not g["typ"] and not g["cr"]]


def zapas(h, l, n=20):
    """Запас ходу: середній розмір останніх 10-30 свічок без аномальних (понад 2 і менше 0.5 медіани)."""
    r = h[-n - 1:-1] - l[-n - 1:-1]; m = np.median(r); r = r[(r <= 2 * m) & (r >= .5 * m)]
    return r.mean()


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    from rynok import candles, fm
    from skaner import tm
    sym, tfs = sys.argv[1].upper(), sys.argv[2:] or ["1w", "1d", "4h", "1h"]
    with ThreadPoolExecutor(4) as ex: D = list(ex.map(lambda t: candles(sym, t, {"1w": 200, "1d": 400}.get(t, 900)), tfs))
    for tf, d in zip(tfs, D):
        h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); E, G, a, Q = inv(h, l, c); N, px, A = len(c), c[-1], a[-1]; z = zapas(h, l)
        print(f"\n=== {sym} {tf} | ціна {fm(px)} о {tm(d.index[-1] + (d.index[-1] - d.index[-2]))} | фаза: {['перехідна', 'НАКОПИЧЕННЯ (чекати пробій)', 'РЕАЛІЗАЦІЯ (чекати відбій)'][faza(h, l, c, a, N - 1)]} | запас ходу свічки {fm(z)} ({z / px:.2%})")
        for name, X in (("ВИЩЕ", sorted((g for g in G if g["y"] > px), key=lambda g: g["y"])[:3]), ("НИЖЧЕ", sorted((g for g in G if g["y"] <= px), key=lambda g: -g["y"])[:3])):
            print(f"{name}: " + ("; ".join(f"{fm(g['y'])} ({g['typ']}, дотиків {g['n']}, заколів {g['z']}{', дзеркальний' if g['cr'] else ''}, основа {tm(d.index[g['b']])}, {abs(g['y'] - px) / A:.1f} ATR)" for g in X) or "рівнів немає"))
        up, dn = sorted(g["y"] for g in Q if g["y"] > px)[:3], sorted((g["y"] for g in Q if g["y"] <= px), reverse=True)[:3]
        print("РОЗМІТКА без підтвердження (одна точка): вище " + (", ".join(map(fm, up)) or "-") + "; нижче " + (", ".join(map(fm, dn)) or "-"))
        for e in E:
            if e["i"] >= N - 3: print(f"ПОДІЯ {tm(d.index[e['i']])}: {e['vid']} {fm(e['y'])} {'ЛОНГ' if e['s'] == 1 else 'ШОРТ'}, {e['typ']}, дотиків {e['n']}, стоп {fm(e['stop'])}")
