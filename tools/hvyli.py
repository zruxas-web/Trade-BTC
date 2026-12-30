#!/usr/bin/env python3
"""Хвилі Елліотта: зигзаг за ATR (причинний), жорсткі правила, пошук розміток, зняття ліквідності, імбаланси.
Модуль без мережі. Користуються rynok.py, grafik.py, hvyli_test.py."""
import numpy as np



def zigzag(h, l, a, k):
    """Чергові вершини/низи. Новий екстремум підтверджено, коли ціна відійшла від нього на k*ATR.
    Повертає [(бар, ціна, +1 вершина / -1 низ, бар підтвердження)] і поточний непідтверджений екстремум."""
    h, l, a = map(np.ndarray.tolist, (h, l, a))
    out, d = [], 0
    hi, hii, lo, loi = h[0], 0, l[0], 0
    for i in range(1, len(h)):
        t = k * a[i]
        if h[i] > hi: hi, hii = h[i], i
        if l[i] < lo: lo, loi = l[i], i
        if d >= 0 and hii < i and hi - l[i] >= t:
            out.append((hii, hi, 1, i)); d = -1
            lo, loi = min((l[j], j) for j in range(hii + 1, i + 1)); hi, hii = h[i], i
        elif d <= 0 and loi < i and h[i] - lo >= t:
            out.append((loi, lo, -1, i)); d = 1
            hi, hii = max((h[j], j) for j in range(loi + 1, i + 1)); lo, loi = l[i], i
        if d == 1: lo, loi = l[i], i
        if d == -1: hi, hii = h[i], i
    return out, ((hii, hi, 1) if d == 1 else (loi, lo, -1))


def porushennya(p, diag=False, konspekt=False):
    """Жорсткі правила імпульсу для цін точок 0,1,2[,3[,4[,5]]]. Порожній список = правила дотримано."""
    s = 1 if p[1] > p[0] else -1
    q, bad = [s * x for x in p], []
    if len(q) > 2 and q[2] <= q[0]: bad.append("хвиля 2 зайшла за початок хвилі 1")
    elif konspekt and len(q) > 2 and (q[1] - q[2]) / (q[1] - q[0]) > .764: bad.append("хвиля 2 глибша за 76.4% (конспект користувача)")
    if len(q) > 3 and q[3] <= q[1]: bad.append("хвиля 3 не вийшла за кінець хвилі 1")
    if len(q) > 4 and q[4] <= q[1] and not diag: bad.append("хвиля 4 зайшла в зону хвилі 1 (можливо лише в діагоналі)")
    if konspekt and len(q) > 3 and q[3] - q[2] < q[1] - q[0]: bad.append("хвиля 3 коротша за хвилю 1 (конспект: мінімум така сама)")
    if len(q) > 5:
        w1, w3, w5 = q[1] - q[0], q[3] - q[2], q[5] - q[4]
        if w3 < min(w1, w5): bad.append("хвиля 3 найкоротша")
        if q[5] <= q[3]: bad.append("хвиля 5 не вийшла за кінець хвилі 3 (усічена, рідкість)")
    return bad


def impulsy(q):
    """З підписаних точок [{"x": "(1)", "p": ціна}] дістає послідовності 0-1-2-3-4-5 кожного ступеня для перевірки правил."""
    rom, seqs, cur = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5}, [], {}
    for j, a in enumerate(q):
        x = a["x"].replace("?", "").strip(); par = x.startswith("("); y = x.strip("()")
        deg = "par" if par else "rom" if y in rom else "dig"
        n = rom.get(y, int(y) if y.isdigit() else -1)
        if n == 1 and j: cur[deg] = [q[j - 1]["p"], a["p"]]; seqs.append((deg, cur[deg]))
        elif n > 1 and len(cur.get(deg, [])) == n: cur[deg].append(a["p"])
    return [s for _, s in seqs if len(s) > 2]


KOR = {"a b c", "a b c x y", "w x y", "w x y x z", "a b c d e"}


def perevirka(m):
    """Перевіряє розмітку агента: підписи, правила імпульсу і НУТРОЩІ кожної завершеної хвилі після останньої C.
    1, 3, 5: вкладена ламана i-v. 2, 4: одна з KOR, плюс "budova": {"4": "3-3-5-3-3"} (з чого складається кожна частина)
    і "dribni": ламані цих частин (5 = п'ять рухів за правилами імпульсу, 3 = три). Не сходиться: поясни в "neyasno"."""
    ok = {"1", "2", "3", "4", "5", "A", "B", "C"}; P, S, err, N = m.get("main", []), m.get("sub", []), [], m.get("neyasno", {})
    y = lambda q: q["x"].replace("?", "").strip()
    fd = lambda G, a, b: next((z for z in G if z[0]["p"] == a and z[-1]["p"] == b), None)
    for j, q in enumerate(P):
        if y(q) not in ok and "йде" not in y(q) and not (j == 0 and y(q) == ""): err.append(f"підпис «{q['x']}» не дозволено: початок без підпису, далі 1-5, A-C або «5 йде»")
    D = m.get("diagonal", []); D = set("15AC") if D is True else set(D or [])
    rol = {(a["p"], b["p"]): y(b).replace(" йде", "") for a, b in zip(P, P[1:])}
    if D - set("15AC"): err.append("діагональ буває лише в 1/A (початкова) і в 5/C (кінцева)")
    for g in [P] + S + [m.get("alt", [])]:
        w = rol.get((g[0]["p"], g[-1]["p"])) if g and g is not P else None
        for p in impulsy(g): err += [f"імпульс {p}: {b}" for b in porushennya(p, w in D, True)
                                     if not (g is P and "усічена" in b and "усіч" in m.get("pidpys", {}).get("5", ""))]
        if w in D and len(g) == 6:              # клин: 4 заходить за вершину 1, склад залежить від місця
            s, v = (1 if g[1]["p"] > g[0]["p"] else -1), [k["p"] for k in g]
            if s * (v[4] - v[1]) >= 0: err.append(f"хвиля {w}: діагональ, але 4 не зайшла за вершину 1: це звичайний імпульс")
            t = "5-3-5-3-5" if w in "1A" else "3-3-3-3-3"
            if m.get("budova", {}).get(w) != t: err.append(f"хвиля {w}: діагональ тут має склад {t}, запиши в budova")
    c = max([j for j, q in enumerate(P) if y(q) == "C"], default=0)
    for a, b in zip(P[c:], P[c + 1:]):
        w = y(b)
        if w not in "12345" or w in N and not fd(S, a["p"], b["p"]): continue
        z = fd(S, a["p"], b["p"]); L = " ".join(y(q) for q in z[1:]) if z else ""
        if w in "135":
            if L != "i ii iii iv v": err.append(f"хвиля {w}: нутрощі «{L or 'не розмічено'}», треба п'ять хвиль i-v")
            continue
        if L not in KOR: err.append(f"хвиля {w}: нутрощі «{L or 'не розмічено'}», треба одне з {sorted(KOR)}"); continue
        v, bud = [q["p"] for q in z], m.get("budova", {}).get(w, "").split("-"); e = []
        r, za = abs(v[2] - v[1]) / abs(v[1] - v[0]), (v[3] - v[1]) * (v[1] - v[0]) > 0
        if len(bud) != len(v) - 1: err.append(f"хвиля {w}: budova має назвати {len(v) - 1} частин, напр. 5-3-5 або 3-3-5"); continue
        if L == "a b c d e":
            if set(bud) != {"3"}: e.append("трикутник це 3-3-3-3-3")
            s = 1 if v[1] > v[0] else -1
            if s * (v[3] - v[1]) > 0 or s * (v[4] - v[2]) < 0: e.append("трикутник має звужуватись: c не далі за a, d не далі за b")
            if s * (v[5] - v[3]) > 0: e.append("трикутник: e зайшла за вершину c")
        elif L.startswith("w"):
            if r > 1.382: e.append("x більша за 138% від w")
        elif bud[:3] == ["5", "3", "5"]:
            if r >= 1: e.append("зигзаг: b зайшла за початок a")
            if not za: e.append("зигзаг: c не зайшла за кінець a")
        elif bud[:3] == ["3", "3", "5"]:
            if r < .85: e.append(f"площина: b вернула лише {r:.0%} від a, треба близько 90%+")
            if r > 1.4: e.append("площина: b більша за 140% від a")
        else: e.append(f"будови {'-'.join(bud[:3])} немає: a-b-c це 5-3-5 або 3-3-5")
        for n, (x, t) in enumerate(zip(v, v[1:])):
            q = fd(m.get("dribni", []), x, t)
            if not q or len(q) - 1 != int(bud[n]): e.append(f"частина {n + 1} ({x} > {t}): треба {bud[n]} дрібних рухів у dribni"); continue
            if bud[n] == "5": e += [f"частина {n + 1}: {k}" for k in porushennya([k["p"] for k in q])]
        if e and w not in N: err += [f"хвиля {w}: {k}" for k in e]
    return err


def porady(m, now=None):
    """М'які правила конспекту: не відхиляють розмітку, але їх треба сказати головному. now: час (UTC) для ціни наклонки."""
    import pandas as pd
    P = m.get("main", []); y = lambda q: q["x"].replace("?", "").strip(); T = lambda q: pd.Timestamp(q["t"])
    c = max([j for j, q in enumerate(P) if y(q) == "C"], default=0); W = P[c:]; n = 1
    while n < len(W) and y(W[n]) == str(n): n += 1
    v = [q["p"] for q in W[:n]]; o, B = [], m.get("budova", {})
    if n < 4: return o
    s = 1 if v[1] > v[0] else -1; w1, w3, k = abs(v[1] - v[0]), abs(v[3] - v[2]), abs(v[3] - v[0]) / abs(v[1] - v[0])
    o.append(f"хвиля 3 = {w3 / w1:.2f} хвилі 1, закінчилась на {k:.0%} за Фібо (норма 161.8-261.8%, часто 227.2%)")
    if n < 5: return o
    prosta = lambda w: B.get(w) == "5-3-5"
    if B.get("2") and B.get("4") and prosta("2") == prosta("4"): o.append(f"ЧЕРГУВАННЯ порушено: 2 = {B['2']}, 4 = {B['4']}. За конспектом складна 2 вимагає різкої 4 (і навпаки): рахунок слабший")
    d4 = abs(v[4] - v[3]) / w3; lo, hi = (.5, .618) if prosta("4") else (.382, .5)
    if not lo - .05 <= d4 <= hi + .05: o.append(f"глибина 4 = {d4:.0%}, для її виду звичайно {lo:.0%}-{hi:.0%}")
    ch = (T(W[4]) - T(W[3])) / (T(W[4]) - T(W[0]))
    o.append(f"хвиля 4 зайняла {ch:.0%} часу від початку хвилі 1" + ("" if .3 <= ch <= .7 else ": поза нормою 30-70%"))
    a, b = v[4] + s * w1, v[4] + s * .618 * abs(v[3] - v[0])
    o.append(f"ціль 5: як хвиля 1 = {a:g}; 61.8% шляху 0>3 = {b:g}. " + ("3 довга (від 2.5): головна перша" if w3 / w1 >= 2.5 else "3 коротка: 5 зазвичай довга, головна друга"))
    if now is not None:
        t = (pd.Timestamp(now) - T(W[2])) / (T(W[4]) - T(W[2])); o.append(f"наклонка 2-4 зараз {v[2] + (v[4] - v[2]) * t:.6g}: її пробиття після п'ятої = сигнал на розворот")
    return o


def rozmitky(piv, last, price):
    """Автоматичні варіанти на сусідніх поворотах, що закінчуються на поточному русі."""
    out, P = [], [(i, p) for i, p, *_ in piv] + [last[:2]]
    for n, name in ((6, "імпульс 1-5 завершується або завершено, далі корекція"), (5, "хвилі 1-4 є, йде хвиля 5"),
                    (4, "хвилі 1-3, йде корекція 4"), (3, "хвилі 1-2, можлива хвиля 3")):
        for back in (0, 1):
            w = P[len(P) - n - back:len(P) - back] if len(P) >= n + back else []
            if not w or porushennya([x[1] for x in w]): continue
            v, s = [x[1] for x in w], 1 if w[1][1] > w[0][1] else -1
            r2 = abs(v[2] - v[1]) / abs(v[1] - v[0])
            if not .236 <= r2 < 1: continue
            if n >= 5 and not .146 <= abs(v[4] - v[3]) / abs(v[3] - v[2]) <= .786: continue
            alive = n == 6 or s * (price - v[{3: 2, 4: 1, 5: 4}[n]]) >= 0
            if alive: out.append(dict(name=name, side=s, pts=w, r2=r2))
    return out


def fractals(x, n=5):
    """Бари, де x є максимумом серед n зліва і n справа."""
    w = np.lib.stride_tricks.sliding_window_view(x, 2 * n + 1).max(1)
    return np.flatnonzero(x[n:len(x) - n] == w) + n


def znyattya(x, fr, p, c_now, look=200, late=3):
    """Чи зняв поворот p (вершина ряду x) ліквідність: перейшов за незнятий фрактал, а ціна вже повернулась.
    Для низів передавай -low і -close."""
    for f in fr[np.searchsorted(fr, p - look):np.searchsorted(fr, p - 5)][::-1]:
        if x[p] > x[f] and c_now < x[f] and x[f + 1:max(p - late, f + 1)].max(initial=-np.inf) < x[f]:
            return int(f)
    return -1


def imbalansy(h, l, a, k=.3):
    """Незаповнені FVG (ширина >= k*ATR): (сторона, низ зони, верх зони, бар, заповнено %)."""
    out, N = [], len(h)
    for i in range(1, N - 1):
        for s, lo, hi in ((1, h[i - 1], l[i + 1]), (-1, h[i + 1], l[i - 1])):
            if hi - lo < k * a[i]: continue
            r = (hi - l[i + 2:].min(initial=hi) if s == 1 else h[i + 2:].max(initial=lo) - lo) / (hi - lo)
            if r < 1: out.append((s, lo, hi, i, max(r, 0) * 100))
    return out
