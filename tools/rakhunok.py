#!/usr/bin/env python3
"""Вкладений рахунок хвиль від головного екстремуму: 1, 3, 5 мусять ділитись на п'ять, 2 і 4 на три (або трикутник).

python3 tools/rakhunok.py BTC 15m "2026-12-16 18:00" [k=6] [скільки варіантів=2]
Старт (UTC): головний мінімум (рахунок угору) або максимум (рахунок униз), кінець попередньої корекції.
k: чутливість зигзагу в ATR; менше = дрібніші хвилі й довший рахунок (поворотів має бути до ~50).
Оцінка 0-1 лише порівнює варіанти між собою, це НЕ імовірність. «ціла» = хвиля не ділиться в цьому масштабі,
«НЕ ДІЛИТЬСЯ» = нутрощі не відповідають ролі: такий рахунок слабкий. Остаточно рахує агент.
"""
import sys
from functools import lru_cache
import pandas as pd
from core import atr
from hvyli import zigzag
from rynok import candles, fm


def near(x, lo, hi, w):                     # 1 у зоні, лінійно до 0 на відстані w
    return max(0., 1 - max(lo - x, x - hi, 0) / w)


class Rakh:
    def __init__(s, pts):                   # pts: [(час, ціна)], чергуються
        s.t, s.p = [x[0].value / 3.6e12 for x in pts], [x[1] for x in pts]
        s.pts = pts; s.best = lru_cache(None)(s._best); s.mot = lru_cache(None)(s._mot); s.cor = lru_cache(None)(s._cor)

    def _best(s, i, j, role):               # role 5 або 3 -> (оцінка, вид, внутрішні точки)
        if j - i == 1: return .5, "ціла", ()
        r = s.mot(i, j) if role == 5 else s.cor(i, j)
        return r or (.05, "НЕ ДІЛИТЬСЯ", ())

    def soft(s, q, z=1):                    # q: індекси 0..n імпульсу; None = порушено правило
        g = 1 if s.p[q[1]] > s.p[q[0]] else -1; v = [g * s.p[x] for x in q]; L = [abs(b - a) for a, b in zip(v, v[1:])]; T = [max(s.t[b] - s.t[a], .25) for a, b in zip(q, q[1:])]
        o = []
        if len(v) > 2:
            r = L[1] / L[0]
            if r > .764 or r < .2: return None
            o += [near(r, .5, .618, .3)] * 2
        if len(v) > 3:
            if v[3] <= v[1]: return None
            o += [near(L[2] / L[0], 1.5, 2.8, 1)] * 2 + [near(T[1] / (T[0] + T[2]), .1, 1, 1.5)]
        if len(v) > 4:
            if v[4] <= v[1] or L[3] / L[2] > .786 or L[2] < L[0]: return None   # конспект: 3 не коротша за 1
            o += [near(L[3] / L[2], .3, .5, .3), near(max(T[1], T[3]) / min(T[1], T[3]), 1, 3, 6)]
        if len(v) > 5:
            if v[5] <= v[3] or L[2] < min(L[0], L[4]): return None
            o += [max(near(L[4] / L[0], .85, 1.2, .8), near(L[4] / (v[3] - v[0]), .55, .7, .3))]
        return sum(o) / len(o)

    def _mot(s, i, j):
        p, up = s.p, s.p[j] > s.p[i]; g = 1 if up else -1; w = [g * x for x in p]
        if (j - i) % 2 == 0 or w[i] > min(w[i:j + 1]) or w[j] < max(w[i:j + 1]): return None
        B = None
        for a in range(i + 1, j - 3, 2):
            if w[a] < max(w[i:a + 1]): continue
            for b in range(a + 1, j - 2, 2):
                if w[b] > min(w[a:b + 1]) or w[b] <= w[i]: continue
                for c in range(b + 1, j - 1, 2):
                    if w[c] < max(w[b:c + 1]) or w[c] <= w[a] or w[b] > min(w[b:c + 1]): continue
                    for d in range(c + 1, j, 2):
                        if w[d] > min(w[c:j + 1]): continue
                        q = (i, a, b, c, d, j); f = s.soft(q); kind = "імпульс"
                        if f is None:
                            L = [abs(w[y] - w[x]) for x, y in zip(q, q[1:])]
                            if L[0] > L[2] > L[4] and L[1] > L[3] and L[1] / L[0] <= .8 and w[b] < w[d] <= w[a]: f, kind = .35, "діагональ"
                            else: continue
                        if B and f * .5 + .5 <= B[0]: continue
                        k = sum(s.best(x, y, r)[0] for x, y, r in zip(q, q[1:], (5, 3, 5, 3, 5))) / 5
                        if not B or f * .5 + k * .5 > B[0]: B = f * .5 + k * .5, kind, q
        return B

    def _cor(s, i, j):                      # корекція від i до j; b може зайти за i (неправильна площина)
        g = 1 if s.p[j] > s.p[i] else -1; w = [g * x for x in s.p]
        if (j - i) % 2 == 0 or w[j] < max(w[i:j + 1]) - .4 * abs(w[j] - w[i]): return None
        B = None
        for a in range(i + 1, j - 1, 2):
            A = w[a] - w[i]
            if A <= 0 or w[a] < max(w[i:a + 1]): continue
            for b in range(a + 1, j, 2):
                if w[b] > min(w[a:b + 1]): continue
                r, C = (w[a] - w[b]) / A, w[j] - w[b]
                if r < .2 or r > 1.4 or w[j] < w[a] - (.4 if r > 1 else .15) * A: continue   # b вище старту: c може не дійти до a (зміщена)
                q = (i, a, b, j); f0 = near(C / A, .9, 1.3, 1); m = s.best(a, b, 3)[0]
                for kind, ra, rb, f in (("зигзаг 5-3-5", 5, 5, near(r, .35, .65, .25)), ("площина 3-3-5", 3, 5, near(r, .9, 1.2, .2)), ("подвійна W-X-Y", 3, 3, .35)):
                    if kind[1] == "л" and r < .85 or kind[0] == "з" and (r > .9 or w[j] <= w[a]): continue   # площина: b вертає ~90% a; зигзаг: c заходить за a
                    v = (f + f0) / 4 + (s.best(i, a, ra)[0] + m + s.best(b, j, rb)[0]) / 6
                    if not B or v > B[0]: B = v, kind, q
        for a in range(i + 1, j - 3, 2):    # трикутник, що звужується
            for b in range(a + 1, j - 2, 2):
                for c in range(b + 1, j - 1, 2):
                    if not w[c] < w[a]: continue
                    for d in range(c + 1, j, 2):
                        if w[b] < w[d] and w[d] < w[j] < w[c] and w[a] == max(w[i:j + 1]) and w[b] == min(w[a:j + 1]):
                            q = (i, a, b, c, d, j); v = .3 + sum(s.best(x, y, 3)[0] for x, y in zip(q, q[1:])) / 10
                            if not B or v > B[0]: B = v, "трикутник", q
        return B

    def vidkryti(s, n):
        """Незавершені рахунки від точки 0 до останньої: n хвиль, остання ще йде."""
        N, out = len(s.p) - 1, []; g = 1 if s.p[1] > s.p[0] else -1; w = [g * x for x in s.p]
        def go(q):
            k = len(q)                      # k-та хвиля наступна
            if k == n:
                if (N - q[-1]) % 2 == 0: return   # напрямок останньої хвилі
                imp = k % 2 == 1; seg = w[q[-1]:N + 1]
                if imp and seg[0] > min(seg): return
                f = s.soft(q + (N,)) if not imp or k == 1 or w[N] > w[q[-2]] else s.soft(q)
                if f is None and imp: f = s.soft(q)
                if f is None: return
                kids = [s.best(x, y, 5 if m % 2 == 0 else 3) for m, (x, y) in enumerate(zip(q, q[1:]))]
                out.append((f * .5 + .5 * sum(x[0] for x in kids) / max(len(kids), 1), q + (N,))); return
            for e in range(q[-1] + 1, N, 2):
                seg = w[q[-1]:e + 1]
                if k % 2 and (w[e] < max(seg) or seg[0] > min(seg)) or k % 2 == 0 and w[e] > min(seg): continue
                if k > 1 and s.soft(q + (e,)) is None: continue
                go(q + (e,))
        go((0,)); return sorted(out, reverse=True)

    def druk(s, q, role, depth=0, names="12345", maxd=2):
        for m, (x, y) in enumerate(zip(q, q[1:])):
            r = role[m]; last = depth == 0 and m == len(q) - 2
            v, kind, sub = (0, "ЩЕ ЙДЕ", ()) if last else s.best(x, y, r)
            print("   " * (depth + 1) + f"{names[m]}: {fm(s.p[x])} ({s.pts[x][0]:%d.%m %H:%M}) > {fm(s.p[y])} ({s.pts[y][0]:%d.%m %H:%M}) {kind} {v:.2f}")
            if sub and depth < maxd:
                five = len(sub) == 6; tri = kind == "трикутник"
                s.druk(sub, (3,) * 5 if tri else (5, 3, 5, 3, 5) if five else (5, 3, 5) if "зигзаг" in kind else (3, 3, 5) if "площ" in kind else (3, 3, 3), depth + 1, "abcde" if tri else "12345" if five else "WXY" if "W" in kind else "abc", maxd)


if __name__ == "__main__":
    sym, tf, st = sys.argv[1:4]; k = float(sys.argv[4]) if len(sys.argv) > 4 else 6; top = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    d = candles(sym, tf, 1440 if tf != "1d" else 900); h, l, c = (d[x].to_numpy() for x in ("high", "low", "close"))
    piv, last = zigzag(h, l, atr(h, l, c), k); i0 = d.index.get_indexer([pd.Timestamp(st)], "nearest")[0]
    P = [(d.index[i], p) for i, p, *_ in piv + [last]]; near0 = min(range(len(P)), key=lambda x: abs((P[x][0] - d.index[i0]).total_seconds())); P = P[near0:]
    print(f"=== {sym} {tf} k={k} старт {fm(P[0][1])} {P[0][0]:%d.%m %H:%M}, поворотів {len(P)}, ціна {fm(c[-1])}, дані до {d.index[-1]} UTC")
    print(" > ".join(f"{fm(p)} ({t:%d.%m %H:%M})" for t, p in P)); R = Rakh(P)
    for n in (5, 4, 3, 2):
        V = R.vidkryti(n); print(f"\n--- Йде хвиля {n}: варіантів {len(V)}")
        for v, q in V[:top]: print(f"  оцінка {v:.2f}"); R.druk(q, (5, 3, 5, 3, 5), maxd=1)
