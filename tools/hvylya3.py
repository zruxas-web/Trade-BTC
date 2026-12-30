#!/usr/bin/env python3
"""Пошук «кінець хвилі 2, початок хвилі 3» за конспектом користувача (docs/konspekt-hvyli.md).

python3 tools/hvylya3.py ZEC 15m 1h 4h      # живі кандидати (свічки OKX)
python3 tools/hvylya3.py --skan             # короткий огляд: BTC ZEC SOL XAU US100, 15m і 1h, найповніші схеми
Схема: 5 хвиль > корекція ABC > хвиля 1 > хвиля 2 (відкат 50-61.8%, не глибше 76.4%) > хвиля 3.
Стоп за точкою C (початок хвилі 1). TP1 161.8% (70%), TP2 227.2% (30%); Фібо від початку хвилі 1 (0) до її кінця (100).
Усе причинне: кандидат відомий лише з бару підтвердження вершини хвилі 1.
"""
import sys
import numpy as np
from core import atr
from hvyli import zigzag, porushennya
SMALL = 2.5                                                   # внутрішні хвилі: зигзаг у 2.5 раза дрібніший
FIB = {"zone": (.5, .618), "max": .764, "tp": ((1.618, .7), (2.272, .3))}


def kontekst(p, q):
    """p: [(ціна*s, тип*s)], q: індекс C (низ). Повертає (хвиль у попередньому рості, хвиль у корекції, глибина корекції)."""
    j, y = q - 1, None
    while j >= 0 and not (p[j][1] < 0 and p[j][0] < p[q][0]):             # назад до низу, нижчого за C
        if p[j][1] > 0 and (y is None or p[j][0] > p[y][0]): y = j
        j -= 1
    if y is None or j < 0: return 0, 0, 0.
    j, x = y - 1, None
    while j >= 0 and not (p[j][1] > 0 and p[j][0] > p[y][0]):             # назад до вершини, вищої за Y
        if p[j][1] < 0 and (x is None or p[j][0] < p[x][0]): x = j
        j -= 1
    if x is None: return 0, 0, 0.
    n = y - x
    if n == 5 and porushennya([v[0] for v in p[x:y + 1]]): n = -5          # п'ять рухів, але правила порушено
    return n, q - y, (p[y][0] - p[q][0]) / (p[y][0] - p[x][0])


def kandydaty(h, l, c, k, cap=600):
    """Усі хвилі 1 на зигзазі k і доля їхньої хвилі 2."""
    a = atr(h, l, c); P, _ = zigzag(h, l, a, k); S, _ = zigzag(h, l, a, k / SMALL)
    Sb = np.array([x[0] for x in S]); N, out = len(c), []
    for s in (1, -1):
        hh, ll, cc = (h.tolist(), l.tolist(), c.tolist()) if s == 1 else ((-l).tolist(), (-h).tolist(), (-c).tolist())
        p = [(x[1] * s, x[2] * s) for x in P]
        for q in range(2, len(P)):
            if p[q][1] != 1: continue
            i0, i1, t = P[q - 1][0], P[q][0], P[q][3]; p0, p1 = p[q - 1][0], p[q][0]; L = p1 - p0
            if L <= 0: continue                                                # мертвий ринок без руху
            u, v = np.searchsorted(Sb, i0), np.searchsorted(Sb, i1)
            w1 = int(v - u) if v < len(Sb) and Sb[u] == i0 and Sb[v] == i1 else 0
            if w1 == 5 and porushennya([S[j][1] * s for j in range(u, v + 1)]): w1 = -5
            imp, cor, dep = kontekst(p, q - 1)
            # хвиля 2 бар за баром
            j2, lo, jl, conf, A, B, st = v + 1, p1, i1, None, None, None, "йде хвиля 2"
            for i in range(i1 + 1, min(N, i1 + cap)):
                if ll[i] < lo: lo, jl = ll[i], i
                while j2 < len(S) and S[j2][3] <= i:
                    y = S[j2]
                    if y[2] * s < 0: A = y[1] * s if A is None else A
                    elif A is not None: B = (y[1] * s, y[0])
                    j2 += 1
                r = (p1 - lo) / L
                if r > FIB["max"]: st = "СКАСОВАНО: глибше 76.4%"; break
                if hh[i] > p1 and i > t: st = "хвиля 1 продовжилась або хвиля 3 вже пішла"; break
                if i >= t and r >= FIB["zone"][0] and B and jl > B[1] and lo < A and cc[i] > B[0]:
                    conf = i; st = "ПІДТВЕРДЖЕНО: хвиля 2 дала abc, ціна закрилась за b"; break
            out.append(dict(s=s, k=k, i0=i0, i1=i1, t=t, p0=p0, p1=p1, L=L, imp=imp, cor=cor, dep=dep, w1=w1, lo=lo, jl=jl,
                            r=(p1 - lo) / L, conf=conf, st=st, end=i, b=B[0] if B else None))
    return out


def riven(z, f):
    """Ціна рівня Фібо (0 = початок хвилі 1, 1 = кінець) у справжньому знаку."""
    return z["s"] * (z["p0"] + f * z["L"])


def ok_ctx(z): return z["imp"] >= 5 and z["cor"] == 3 and .236 <= z["dep"] <= .786


def bal(z):
    """Скільки з 5 умов конспекту виконано: [(так/ні, назва)]."""
    return [(z["imp"] >= 5, f"перед корекцією 5 хвиль (бачу {abs(z['imp'])}{', правила порушено' if z['imp'] < 0 else ''})"),
            (z["cor"] == 3, f"корекція ABC (бачу {z['cor']} рух.)"), (z["w1"] in (5, 7, 9), f"хвиля 1 з п'яти (бачу {abs(z['w1'])})"),
            (z["r"] >= .5, f"хвиля 2 дійшла до 50% (зараз {z['r']:.0%})"), (z["conf"] is not None, "abc у хвилі 2 і закриття за b")]


def zhyvi(sym, tf):
    from rynok import candles
    d = candles(sym, tf, 900); h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); N, Z = len(c), {}
    for k in (6, 5, 4, 3, 2):
        for z in kandydaty(h, l, c, k):
            fresh = z["conf"] is not None and z["conf"] >= N - 4 or z["conf"] is None and z["end"] == N - 1 and z["st"] == "йде хвиля 2"
            q = sum(b for b, _ in bal(z))
            if fresh and q > Z.get((z["i0"], z["i1"]), (0,))[0]: Z[z["i0"], z["i1"]] = (q, z)
    return d, sorted(Z.values(), key=lambda x: -x[0])


def main():
    from concurrent.futures import ThreadPoolExecutor
    from rynok import fm
    skan = sys.argv[1] == "--skan"
    jobs = [(s, t) for s in ("BTC", "ZEC", "SOL", "XAU", "US100") for t in ("15m", "1h")] if skan else [(sys.argv[1].upper(), t) for t in sys.argv[2:] or ["15m", "1h", "4h"]]
    with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda j: zhyvi(*j), jobs))
    for (sym, tf), (d, Z) in zip(jobs, res):
        tm = lambda i: d.index[i].strftime("%d.%m %H:%M"); px = d.close.iloc[-1]
        print(f"\n=== {sym} {tf} | ціна {fm(px)} | закрита свічка {tm(-1)} UTC" + ("" if Z else " | живих кандидатів немає"))
        for q, z in Z[:1 if skan else 4]:
            f = lambda x: fm(riven(z, x)); s = z["s"]
            print(f"{q}/5 {'ЛОНГ' if s == 1 else 'ШОРТ'} (k={z['k']}) хвиля 1: {f(0)} [{tm(z['i0'])}] > {f(1)} [{tm(z['i1'])}] | край хвилі 2: {fm(s * z['lo'])} [{tm(z['jl'])}] = {z['r']:.0%} | {z['st']}\n"
                  f"   зона 50-61.8%: {f(.5)} - {f(.382)} | зламано за 76.4%: {f(.236)} | C (стоп): {f(0)} | TP1 {f(1.618)} TP2 {f(2.272)}" + (f" | b: {fm(s * z['b'])}" if z["b"] else "")
                  + "\n   " + "; ".join(("+ " if b else "- ") + t for b, t in bal(z)))
            if z["conf"] is not None:
                e, st = s * px, z["lo"]
                if e > st: print(f"   ПІДТВЕРДЖЕННЯ {tm(z['conf'])}. Від поточної ціни: стоп за хвилею 2 {fm(s * st)} ({(e - st) / px:.2%}), до TP1 {(z['p0'] + 1.618 * z['L'] - e) / (e - st):.1f}R")


if __name__ == "__main__":
    main()
