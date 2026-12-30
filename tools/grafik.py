#!/usr/bin/env python3
"""Малює розмітку агента на свічках data/live (спершу tools/rynok.py) і ПЕРЕВІРЯЄ її.

python3 tools/grafik.py rozmitka.json out.png
{"sym":"BTC","tf":"15m","bars":220,"title":"короткий висновок",
 "main":[{"t":"2026-12-30 14:45","p":49235,"x":"1"}, ...],   основний рахунок, час UTC відкриття свічки
 "sub":[[точки],[точки]],                                    нутрощі хвиль: перша точка кожної без підпису (""), далі i-v або a b c
 "budova":{"2":"5-3-5","4":"3-3-5"}, "dribni":[[точки]],     склад кожної корекції і її найменші рухи (у TradingView видно на 15m і менше)
 "pidpys":{"4":"3-3-5 + x-y"},                               короткий підпис виду корекції біля хвилі
 "neyasno":{"1":"чому не ділиться"},                         чесне зізнання замість підгонки
 "alt":[...],                                                запасний рахунок (пунктир)
 "impulse":[[ціни точок 0..5]],                              додаткові імпульси для перевірки; підписані 1-5, (1)-(5), i-v
                                                            в main і alt перевіряються самі
 "diagonal":["1"] або ["5"],                                 клин: 1/A з budova "5-3-5-3-5", 5/C з "3-3-3-3-3"; 4 заходить за вершину 1
                                                            усічена п'ята: "pidpys":{"5":"усічена"}
 "zones":[{"lo":1,"hi":2,"x":"імбаланс","t":"час початку"}],
 "levels":[{"p":1,"x":"ліквідність"}], "invalid":47660}
Помилка розмітки (точка не на екстремумі свічки, порушене правило) = картинки немає.
Потрібен matplotlib: pip install matplotlib
"""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import DATA, atr
from hvyli import porushennya, perevirka, porady
from rynok import fm
BG, INK, MUT, GRID, UP, DN, ZN, BAD = "#191919", "#efefef", "#9c9c9c", "#2c2c2c", "#338ced", "#e76624", "#00a888", "#dc3c3d"


def main():
    m = json.load(open(sys.argv[1])); d = pd.read_csv(DATA / "live" / f"{m['sym']}_{m['tf']}.csv", parse_dates=["time"], index_col="time")
    h, l, c = (d[k].to_numpy() for k in ("high", "low", "close")); A = atr(h, l, c)[-1]; err = []
    subs = m.get("sub", [])
    for g, Q in [("main", m.get("main", [])), ("alt", m.get("alt", []))] + [("sub", x) for x in subs]:
        for q in Q:
            i = d.index.get_indexer([pd.Timestamp(q["t"])])[0]
            if i < 0: err.append(f"{g} {q['x']}: свічки {q['t']} немає в {m['tf']}"); continue
            if min(abs(h[i] - q["p"]), abs(l[i] - q["p"])) > .1 * A: err.append(f"{g} {q['x']}: {q['p']} не екстремум свічки {q['t']} (макс {h[i]}, мін {l[i]})")
            q["i"], q["s"] = i, 1 if abs(h[i] - q["p"]) <= abs(l[i] - q["p"]) else -1
    err += [f"імпульс {p}: {b}" for p in m.get("impulse", []) for b in porushennya(p, m.get("diagonal", False), True)] + perevirka(m)
    if err: raise SystemExit("РОЗМІТКА З ПОМИЛКАМИ:\n" + "\n".join(err))
    for x in porady(m, d.index[-1]): print("КОНСПЕКТ:", x)
    first = min([q["i"] for g in ("main", "alt") for q in m.get(g, [])] or [len(d)])
    n0 = max(0, min(len(d) - m.get("bars", 200), first - 8)); v = d.iloc[n0:]; N = len(v); X = np.arange(N)
    fig, ax = plt.subplots(figsize=(12, 7), dpi=130, facecolor=BG); ax.set_facecolor(BG)
    col = np.where(v.close >= v.open, UP, DN); w = max(.6, 620 / N * .62)
    ax.vlines(X, v.low, v.high, color=col, lw=.9); ax.vlines(X, v[["open", "close"]].min(axis=1), v[["open", "close"]].max(axis=1) + A * .01, color=col, lw=w)
    lo, hi = v.low.min(), v.high.max(); H0 = hi - lo                        # рівні трохи поза видимим діапазоном розширюють його
    for p, x in [(q["p"], q["x"]) for q in m.get("levels", [])] + ([(m["invalid"], "скасування")] if m.get("invalid") else []):
        if p < v.low.min() - H0 * .4 or p > v.high.max() + H0 * .4: print(f"УВАГА: рівень «{x}» {fm(p)} поза картинкою")
        else: lo, hi = min(lo, p), max(hi, p)
    pad = (hi - lo) * .09; ax.set_ylim(lo - pad, hi + pad); R = N + max(N * .17, 12); ax.set_xlim(-2, R)
    tags = []
    for z in m.get("zones", []):
        s = max(d.index.searchsorted(pd.Timestamp(z["t"])) - n0, 0) if z.get("t") else 0
        ax.fill_between([s, N + 1], z["lo"], z["hi"], color=ZN, alpha=.22, lw=0); tags.append(((z["lo"] + z["hi"]) / 2, f"{z['x']} {fm(z['lo'])}-{fm(z['hi'])}", ZN))
    for q in m.get("levels", []): ax.hlines(q["p"], 0, N + 1, color=MUT, lw=.9, ls=(0, (5, 4))); tags.append((q["p"], f"{q['x']} {fm(q['p'])}", MUT))
    if m.get("invalid"): ax.hlines(m["invalid"], 0, N + 1, color=BAD, lw=1.5); tags.append((m["invalid"], f"✕ скасування {fm(m['invalid'])}", BAD))
    tags.append((c[-1], f"ціна {fm(c[-1])}", INK))
    tags = sorted(t for t in tags if lo - pad < t[0] < hi + pad); ys, gap = [], (hi - lo + 2 * pad) * .032
    for p, *_ in tags: ys.append(max(p, ys[-1] + gap) if ys else p)
    over = ys[-1] - (hi + pad * .8) if ys else 0
    if over > 0: ys = [y - over for y in ys]
    for (p, x, k), y in zip(tags, ys): ax.plot([N + 1, N + 3], [p, y], color=k, lw=.9); ax.text(N + 3.5, y, x, color=INK, fontsize=8.5, va="center")
    for g, k, ls, fs in (("alt", MUT, (0, (3, 3)), 10), ("main", INK, "-", 13)):
        Q = m.get(g, [])
        if not Q: continue
        ax.plot([q["i"] - n0 for q in Q], [q["p"] for q in Q], color=k, lw=1.6 if g == "main" else 1.1, ls=ls, label="основний рахунок" if g == "main" else "запасний рахунок")
        if g == "main":
            for q in Q[max([j for j, z in enumerate(Q) if z["x"] == "C"], default=0):]:
                if q["x"] in m.get("pidpys", {}): ax.annotate(m["pidpys"][q["x"]], (q["i"] - n0, q["p"]), xytext=(0, q["s"] * 42), textcoords="offset points", color=MUT, fontsize=9, ha="center", va="center")
        for q in Q: ax.annotate(q["x"], (q["i"] - n0, q["p"]), xytext=(0, q["s"] * (11 if g == "main" else 25)), textcoords="offset points", color=k, fontsize=fs, weight="bold", ha="center", va="center")
    ends = {q["p"] for q in m.get("main", [])}
    for z in subs:
        ax.plot([q["i"] - n0 for q in z], [q["p"] for q in z], color=ZN, lw=1)
        for q in z:
            if q["x"]: ax.annotate(q["x"], (q["i"] - n0, q["p"]), xytext=(0, q["s"] * (27 if q["p"] in ends else 9)), textcoords="offset points", color=ZN, fontsize=9.5, ha="center", va="center")
    loc = v.index.tz_localize("UTC").tz_convert("Europe/Copenhagen"); tk = np.linspace(0, N - 1, 8).astype(int)
    ax.set_xticks(tk, [loc[i].strftime("%d.%m\n%H:%M") for i in tk]); ax.tick_params(colors=MUT, length=0, labelsize=8.5); ax.yaxis.set_major_formatter(lambda y, _: fm(y))
    ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); [s.set_visible(False) for s in ax.spines.values()]
    if m.get("alt"): ax.legend(loc="lower left", frameon=False, labelcolor=INK, fontsize=9)
    ax.set_title(f"{m['sym']} {m['tf']} · {m.get('title', '')}", color=INK, fontsize=13, loc="left", weight="bold", pad=24)
    ax.text(0, 1.015, f"Ф'ючерс OKX · час Копенгагена · сині свічки вгору, помаранчеві вниз · розмітка агента, на історії не підтверджена", transform=ax.transAxes, color=MUT, fontsize=8.5)
    fig.tight_layout(); fig.savefig(sys.argv[2], facecolor=BG); print("ГОТОВО", sys.argv[2])


if __name__ == "__main__":
    main()
