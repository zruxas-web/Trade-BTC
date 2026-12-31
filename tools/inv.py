#!/usr/bin/env python3
"""INV: рівні за конспектом користувача (docs/konspekt-inv.md). Усе причинне: лише закриті свічки.

python3 tools/inv.py BTC [1w 1d 4h 1h]    # живі рівні, фаза, запас ходу, події останніх свічок (OKX)
python3 tools/inv.py --kor                # модель 2: монети Bybit, що не корелюють із BTC
python3 tools/inv.py --skan               # щогодинна перевірка (модель 1: BTC ETH SOL; модель 2: некорельовані): готовий текст для Telegram або ТИХО (пам'ять data/skan_inv.json)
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


def oznaky(h, l, c, a, i, y, s, lp=None, m=40):
    """Передумови пробою рівня y у бік s за барами до i включно (сторінки 6617-6620)."""
    j = max(0, i - m + 1); H, L, C = (h[j:i + 1], l[j:i + 1], c[j:i + 1]) if s == 1 else (-l[j:i + 1], -h[j:i + 1], -c[j:i + 1]); Y, A = y * s, a[i]
    t = np.flatnonzero(H >= Y - .25 * A); dep = Y - L; g = [dep[p + 1:q].max() for p, q in zip(t[:-1], t[1:]) if q - p > 1 and dep[p + 1:q].max() > .5 * A]
    last = dep[t[-1]:].max() if len(t) else np.inf; g = [x for x in g if x != last]; n5 = (H[-5:] - L[-5:]).mean() / A
    return dict(kontakt=float((dep[-6:] <= 1.3 * A).mean()), bary=n5, pidzh=bool(dep[-5:].max() <= 1.6 * A and dep[-5:].max() < dep[-15:-5].max() * .8),
                retest=bool(len(t) and len(H) - 1 - t[-1] <= 10), slabka=bool(len(t) and len(H) - 1 - t[-1] >= 2 and last <= 1.5 * A),
                pidhvat=bool(g and last <= .55 * g[-1]), bezlp=bool(lp is not None and 0 < i - lp <= 10 and dep[-(i - lp):].max() <= 1.5 * A), stop=s * (L[-5:].min() - .1 * A))


def inv(h, l, c, k=K, sproby=False):
    """(події, рівні зараз, atr, розмітка). Подія: dict(i, vid, s, y, stop, n, typ, faz, vprytul, zakol). sproby: ще й перший вихід за рівень усередині свічки."""
    a = atr(h, l, c); P, _ = zigzag(h, l, a, k); N = len(c); C, ev, q = [], [], 0          # C: кандидати і рівні
    h, l, c, A = h.tolist(), l.tolist(), c.tolist(), a.tolist(); H, L, X = map(np.array, (h, l, c))
    for i in range(1, N):
        at = A[i]
        if sproby:
            for g in C:
                if not g["typ"] or (c[i - 1] - g["y"]) * g["side"] <= 0: continue
                y, s, u = g["y"], -g["side"], A[i - 1]; e = h if s == 1 else l
                if (e[i] - y) * s >= .05 * u > (e[i - 1] - y) * s:
                    nx = [(x["y"] - y) * s for x in C if x["typ"] and (x["y"] - y) * s > .7 * u]
                    ev.append(dict(i=i, vid="спроба", s=s, y=y, stop=y - s * u, n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=abs(c[i - 1] - y) < NEAR * u, zakol=g["z"], nx=min(nx, default=np.inf), lp=g.get("lp")))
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
                    nx = [(x["y"] - y) * -s for x in C if x["typ"] and (x["y"] - y) * -s > .7 * at]
                    ev.append(dict(nx=min(nx, default=np.inf), lp=g.get("lp"), i=i, vid="пробій", s=-s, y=y, stop=y + s * at, n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=abs(c[i - 1] - y) < NEAR * A[i - 1], zakol=g["z"]))
                g["side"] = -s; g["cr"] += 1; g["out"] = i; g["far"] = False; g["ret"] = True; g["last"] = i
            elif ext < -NEAR * at and dist > 0:                                            # закол: тінь за рівнем, закриття назад
                if g["far"]:
                    g["z"] += 1; g["n"] += 1; g["last"] = g["lp"] = i
                    ev.append(dict(i=i, vid="ЛП", s=s, y=y, stop=(l[i] - .3 * at) if s == 1 else (h[i] + .3 * at), n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=False, zakol=g["z"])); g["far"] = False
            elif ext <= NEAR * at and dist > 0:
                if g["far"]:
                    g["n"] += 1; g["last"] = i
                    ev.append(dict(i=i, vid="дзеркало" if g["ret"] else "відбій", s=s, y=y, stop=y - s * .7 * at, n=g["n"], typ=g["typ"], faz=faza(H, L, X, a, i - 1), vprytul=False, zakol=g["z"])); g["far"] = False; g["ret"] = False
            elif ext > 1.5 * at: g["far"] = True
        C = [g for g in C if g["cr"] < 2 and i - g["last"] < LIFE and not (g["z"] > 1 and g["n"] < 4)]
    return ev, [g for g in C if g["typ"]], a, [g for g in C if not g["typ"] and not g["cr"]]


def zapas(h, l, n=30):
    """Запас ходу за конспектом: середній розмір останніх 30 свічок без тих, що понад 1.5 і менше 0.5 середнього."""
    r = h[-n:] - l[-n:]; m = r.mean(); r = r[(r <= 1.5 * m) & (r >= .5 * m)]
    return r.mean()


ZN = {"BTC": "🟠", "ETH": "🔷", "SOL": "🔵"}                                              # модель 1; решта монет: модель 2
KMAX, VMIN, NOVA = .7, 3e6, 90                                                            # кореляція з BTC на 5m і 15m, оборот за добу в USDT, днів від лістингу
STAB = {"USDC", "FDUSD", "TUSD", "DAI", "USDE", "PAXG", "XAUT", "BTC", "ETH", "SOL"}


def syhnal(sym, d, D, tf="4h", model=1, dod=""):
    """Робочий сигнал: рівень, 3+ дотики, закриття за рівнем, за трендом дня. [(стадія, ключ, текст)]; ПРОБІЙ або ЗАКРІПЛЕННЯ (друге закриття за рівнем). Модель 2: лише ЗАКРІПЛЕННЯ. Останній рядок «@стадія стоп» для бек-тесту."""
    from rynok import fm
    from skaner import tm
    h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); E, G, a, _ = inv(h, l, c); N = len(c); em = D["close"].ewm(span=50).mean(); out = {}
    for e in E:
        i, s, y = e["i"], e["s"], e["y"]
        if e["vid"] != "пробій" or e["n"] < 3 or i < max(N - 2, 6): continue
        t0 = d.index[i] + (d.index[1] - d.index[0]); k = D.index.searchsorted(t0 - (D.index[1] - D.index[0]), side="right") - 1
        if k < 0 or (D["close"].iloc[k] - em.iloc[k]) * s <= 0 or (i == N - 2 and (c[-1] - y) * s <= 0) or (model == 2 and i == N - 1): continue
        st = (l[i - 5:i + 1].min() - .1 * a[i]) if s == 1 else (h[i - 5:i + 1].max() + .1 * a[i]); vid = "ПРОБІЙ" if i == N - 1 else "ЗАКРІПЛЕННЯ"; px = c[-1]; r = abs(px - st); nx = e["nx"] - (px - y) * s
        t = [f"{ZN.get(sym, '🟣')} {sym} | INV | {vid} | {'ЛОНГ' if s == 1 else 'ШОРТ'}", dod,
             f"{tf} закрилась {'вище' if s == 1 else 'нижче'} рівня {fm(y)} (дотиків: {e['n']}), тренд дня {'вгору' if s == 1 else 'вниз'}." if vid == "ПРОБІЙ" else f"Дві свічки {tf} закрились {'вище' if s == 1 else 'нижче'} рівня {fm(y)} (дотиків: {e['n']}): закріпились.",
             f"Ціна {fm(px)} · стоп {fm(st)} ({r / px:.1%}) · ціль 1:3 {fm(px + 3 * r * s)}",
             f"Перешкода: рівень {fm(y + e['nx'] * s)}, до нього {nx / r:.1f}R" + (": замало для 1:3" if nx < 3 * r else "") if 0 < nx < np.inf else "Перешкод до цілі не видно",
             f"Закріплення ще немає: обережніше дочекатись другої свічки {tf}." if vid == "ПРОБІЙ" else "",
             f"Скасовує: закриття {tf} назад за {fm(y)} · ризик до {'1' if model == 1 else '0.25'}%", f"@{vid} {r / px:.5f}"]
        old = out.get((vid, s))
        if not old or e["n"] > old[2]: out[vid, s] = (f"{sym} {tf} {vid} {s} {d.index[i]:%m%d%H}", "\n".join(x for x in t if x), e["n"])
    return [(k[0], v[0], v[1]) for k, v in out.items()]


GRUPA = {(1, "4h"): None, (2, "4h"): "nekor 4h", (2, "1h"): "nekor 1h"}                      # з чим порівнювати вінрейт: docs/bektest.json


def nekor():
    """Модель 2: монети Bybit з кореляцією до BTC не вище KMAX і на 5m (доба), і на 15m (3 доби). [(монета, k5, k15, оборот, днів від лістингу)], найменш корельовані перші."""
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    from bybit import spysok
    from rynok import candles, get
    by = spysok()
    if not by: raise SystemExit("INV БЕЗ ДАНИХ: немає списку монет Bybit, модель 2 не перевірено")
    I = {x["instId"][:-10]: x for x in get("https://www.okx.com/api/v5/public/instruments?instType=SWAP") if x["settleCcy"] == "USDT" and x["instCategory"] == "1" and x["state"] == "live"}
    V = {x["instId"][:-10]: float(x["volCcy24h"]) * float(x["last"] or 0) for x in get("https://www.okx.com/api/v5/market/tickers?instType=SWAP") if x["instId"].endswith("-USDT-SWAP")}
    S = [s for s in I if s in by and s not in STAB and V.get(s, 0) >= VMIN]; ret = lambda s, t: np.log(candles(s, t, 289)["close"]).diff(); B = {t: ret("BTC", t) for t in ("5m", "15m")}
    def f(s):
        try: return s, *(ret(s, t).corr(B[t], min_periods=96) for t in ("5m", "15m")), V[s], (pd.Timestamp.now() - max(pd.Timestamp(by[s]), pd.Timestamp(int(I[s]["listTime"]), unit="ms"))).days
        except (SystemExit, Exception): return s, np.nan, np.nan, 0, 0
    with ThreadPoolExecutor(8) as ex: R = [x for x in ex.map(f, S)]
    return sorted((x for x in R if max(x[1], x[2]) <= KMAX), key=lambda x: max(x[1], x[2])), len(S), sum(np.isnan(x[1]) for x in R)


def skan():
    import json, time
    from concurrent.futures import ThreadPoolExecutor
    from bektest import ryadky
    from core import DATA
    from rynok import candles
    mem = DATA / "skan_inv.json"; old = json.loads(mem.read_text()) if mem.exists() else {}; new = {}; J = [(s, "4h", 1, "") for s in ZN]
    try: J += [(s, "1h" if dn <= NOVA else "4h", 2, f"Кореляція з BTC: 5m {k5:.2f}, 15m {k15:.2f}" + (f" · нова монета, {dn:.0f} дн." if dn <= NOVA else "")) for s, k5, k15, _, dn in nekor()[0]]
    except SystemExit as e: print(e)
    def f(j):
        try: return syhnal(j[0], candles(j[0], j[1], 600), candles(j[0], "1d", 300), *j[1:])
        except (SystemExit, Exception) as e: return str(e)[:80] or "помилка"
    with ThreadPoolExecutor(6) as ex: R = list(zip(J, ex.map(f, J)))
    bad = [j[0] for j, X in R if isinstance(X, str)]
    for j, X in R:
        for _, k, t in (X if not isinstance(X, str) else []):
            if k in old: continue
            t, b = t.rsplit("\n@", 1); vid, q = b.split(); t += "\n" + ryadky(j[0], j[1], "inv" if vid == "ПРОБІЙ" else "inv2", GRUPA[j[2], j[1]], float(q))
            new[k] = time.time(); print("--- НАДІСЛАТИ ---\n" + t)
    if bad: print("INV БЕЗ ДАНИХ:", ", ".join(bad))
    if not new: print("INV: ТИХО")
    print(f"(перевірено монет: {len(J)}, з них модель 2: {len(J) - len(ZN)})"); mem.write_text(json.dumps({**{k: v for k, v in old.items() if time.time() - v < 30 * 86400}, **new}))


if __name__ == "__main__":
    if "--skan" in sys.argv: skan(); raise SystemExit
    if "--kor" in sys.argv:
        R, n, bad = nekor(); print(f"Модель 2: {len(R)} з {n} монет Bybit з оборотом від {VMIN / 1e6:.0f} млн мають кореляцію до {KMAX} (без даних: {bad})")
        for s, k5, k15, v, dn in R: print(f"{s:12} 5m {k5:5.2f}  15m {k15:5.2f}  оборот {v / 1e6:7.1f} млн  {'НОВА, ' if dn <= NOVA else ''}{dn:.0f} дн.")
        raise SystemExit
    from concurrent.futures import ThreadPoolExecutor
    from rynok import candles, fm
    from skaner import tm
    sym, tfs = sys.argv[1].upper(), sys.argv[2:] or ["1w", "1d", "4h", "1h"]
    with ThreadPoolExecutor(4) as ex: D = list(ex.map(lambda t: candles(sym, t, {"1w": 200, "1d": 400}.get(t, 900)), tfs))
    dn_ = D[tfs.index("1d")] if "1d" in tfs else candles(sym, "1d", 400); zd = zapas(dn_["high"].to_numpy(), dn_["low"].to_numpy()); tr = 1 if dn_["close"].iloc[-1] > dn_["close"].ewm(span=50).mean().iloc[-1] else -1
    sm = min((d for t, d in zip(tfs, D) if t in ("1h", "15m", "5m")), key=lambda d: d.index[1] - d.index[0], default=None)
    print(f"ТРЕНД ДНЯ (EMA50): {'ВГОРУ, пробої лише в лонг' if tr == 1 else 'ВНИЗ, пробої лише в шорт'}")
    if sm is not None and len(x := sm[sm.index > dn_.index[-1] + (dn_.index[-1] - dn_.index[-2]) * .999]): w = x["high"].max() - x["low"].min(); print(f"ЗАПАС ДНЯ: норма {fm(zd)}, сьогодні пройдено {fm(w)} ({w / zd:.0%})")
    for tf, d in zip(tfs, D):
        h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); E, G, a, Q = inv(h, l, c); N, px, A = len(c), c[-1], a[-1]; z = zapas(h, l)
        print(f"\n=== {sym} {tf} | ціна {fm(px)} о {tm(d.index[-1] + (d.index[-1] - d.index[-2]))} | фаза: {['перехідна', 'НАКОПИЧЕННЯ (чекати пробій)', 'РЕАЛІЗАЦІЯ (чекати відбій)'][faza(h, l, c, a, N - 1)]} | запас ходу свічки {fm(z)} ({z / px:.2%})")
        for name, X in (("ВИЩЕ", sorted((g for g in G if g["y"] > px), key=lambda g: g["y"])[:3]), ("НИЖЧЕ", sorted((g for g in G if g["y"] <= px), key=lambda g: -g["y"])[:3])):
            print(f"{name}: " + ("; ".join(f"{fm(g['y'])} ({g['typ']}, дотиків {g['n']}, заколів {g['z']}{', дзеркальний' if g['cr'] else ''}, основа {tm(d.index[g['b']])}, {abs(g['y'] - px) / A:.1f} ATR)" for g in X) or "рівнів немає"))
        up, dn = sorted(g["y"] for g in Q if g["y"] > px)[:3], sorted((g["y"] for g in Q if g["y"] <= px), reverse=True)[:3]
        print("РОЗМІТКА без підтвердження (одна точка): вище " + (", ".join(map(fm, up)) or "-") + "; нижче " + (", ".join(map(fm, dn)) or "-"))
        near = [g for g in G if abs(g["y"] - px) <= 2.5 * A]
        for g in near:
            s = 1 if g["y"] > px else -1; z = oznaky(h, l, c, a, N - 1, g["y"], s, g.get("lp")); nx = min(((x["y"] - g["y"]) * s for x in G if (x["y"] - g["y"]) * s > .7 * A), default=None); st = z["stop"]; r = abs(g["y"] - st)
            pr = [n for k, n in (("pidzh", "піджаття"), ("retest", "ретест"), ("slabka", "слабка реакція"), ("pidhvat", "підхват 50%"), ("bezlp", "немає реакції на ЛП")) if z[k]]
            print(f"ПОРУЧ {fm(g['y'])}, пробій {'вгору ЛОНГ' if s == 1 else 'вниз ШОРТ'} ({'за трендом дня' if s == tr else 'ПРОТИ тренду дня'}): дотиків {g['n']}, передумови: {', '.join(pr) or 'немає'}; технічний стоп {fm(st)}, 1:3 = {fm(g['y'] + 3 * r * s)}, вільно до наступного рівня {'без перешкод' if nx is None else f'{nx / r:.1f}R'}")
        for e in E:
            if e["i"] >= N - 3 and e["vid"] == "пробій":
                k = e["i"]; s = e["s"]; st = (l[k - 5:k + 1].min() - .1 * a[k]) if s == 1 else (h[k - 5:k + 1].max() + .1 * a[k]); ok = tf == "4h" and e["n"] >= 3 and s == tr
                print(f"{'СИГНАЛ' if ok else 'ПОДІЯ'} {tm(d.index[k])}: пробій {fm(e['y'])} {'ЛОНГ' if s == 1 else 'ШОРТ'}, дотиків {e['n']}, {'за трендом дня' if s == tr else 'ПРОТИ тренду дня'}, закриття {fm(c[k])}, технічний стоп {fm(st)}, 1:3 = {fm(c[k] + 3 * (c[k] - st))}")
            elif e["i"] >= N - 3: print(f"ПОДІЯ {tm(d.index[e['i']])}: {e['vid']} {fm(e['y'])} {'ЛОНГ' if e['s'] == 1 else 'ШОРТ'}, {e['typ']}, дотиків {e['n']}, стоп {fm(e['stop'])}")
