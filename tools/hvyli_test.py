#!/usr/bin/env python3
"""Перевірка хвильових входів на історії (data/arh, спершу tools/arhiv5m.py) проти випадкового входу з тим самим
стопом, ціллю й напрямком. Витрати 0.10% на коло. Вхід: відкриття свічки після підтвердження повороту.
Результат: docs/hvyli_test.csv. python3 tools/hvyli_test.py"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr, ema
from hvyli import zigzag, porushennya, fractals, znyattya
COST, HOLD, NR = .001, 400, 10


def outcome(o, h, l, c, i, s, stop, tgt):
    e, j = o[i], min(i + HOLD, len(o))
    H, L = h[i:j], l[i:j]
    bs, bt = (L <= stop, H >= tgt) if s == 1 else (H >= stop, L <= tgt)
    a, b = (int(x.argmax()) if x.any() else 10**9 for x in (bs, bt))
    x = c[j - 1] if a == b == 10**9 else (stop if a <= b else tgt)          # обидва в одній свічці = стоп
    return s * (x - e) / abs(e - stop) - COST * e / abs(e - stop)


def run(job):
    sym, tf = job
    d = pd.read_pickle(DATA / "arh" / f"{sym}.pkl")
    if tf != "5min":
        d = d.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    a, N, rng, rows = atr(h, l, c), len(d), np.random.default_rng(7), []
    e200 = ema(c, 200); fh, fl = fractals(h), fractals(-l)
    for k in (2, 4):
        P, _ = zigzag(h, l, a, k)
        for q in range(2, len(P)):
            t, i = P[q][3], P[q][3] + 1                                      # t: закрита свічка підтвердження
            if i >= N - 1 or i < 300: continue
            s, m, e = -P[q][2], .1 * a[t], o[i]                              # вхід від підтвердженого повороту
            pr = [x[1] for x in P[max(q - 8, 0):q + 1]]
            ret = lambda x, y, z: abs(z - y) / abs(y - x)
            S = {}
            if s * (pr[-2] - pr[-3]) > 0 and .5 <= ret(*pr[-3:]) <= .886: S["хвиля 3"] = pr[-1] + 1.618 * (pr[-2] - pr[-3])
            if q >= 4 and not porushennya(pr[-5:]) and s * (pr[-4] - pr[-5]) > 0 and .236 <= ret(*pr[-3:]) <= .618 and .382 <= ret(*pr[-5:-2]) <= .886:
                S["хвиля 5"] = pr[-1] + pr[-4] - pr[-5]
            if q >= 5 and not porushennya(pr[-6:]) and s * (pr[-5] - pr[-6]) < 0: S["після 5 хвиль"] = pr[-2]
            if q >= 8 and not porushennya(pr[-9:-3]) and s * (pr[-8] - pr[-9]) > 0 and s * (pr[-1] - pr[-3]) < 0 and .382 <= abs(pr[-1] - pr[-4]) / abs(pr[-4] - pr[-9]) <= .786:
                S["після ABC"] = pr[-4]
            if not S: continue
            liq = znyattya(h, fh, P[q][0], c[t]) if s == -1 else znyattya(-l, fl, P[q][0], -c[t])
            stop = pr[-1] - s * m; risk = s * (e - stop)
            for name, tgt in S.items():
                rr = s * (tgt - e) / risk if risk > 0 else 0
                if rr < .8: continue
                ii = rng.integers(max(i - 2000, 300), min(i + 2000, N - 2), NR)
                rnd = np.mean([outcome(o, h, l, c, x, s, o[x] * (1 - s * risk / e), o[x] * (1 + s * rr * risk / e)) for x in ii])
                rows.append((sym, tf, k, name, liq >= 0, s * (c[t] - e200[t]) > 0, d.index[i], s, rr, risk / e, outcome(o, h, l, c, i, s, stop, tgt), rnd))
    return rows


if __name__ == "__main__":
    jobs = [(s, t) for t in ("5min", "15min", "1h", "4h") for s in ("BTC", "ZEC", "SOL", "XAU", "QQQ")]
    with Pool(4) as p: R = [r for x in p.imap_unordered(run, jobs) for r in x]
    R = pd.DataFrame(R, columns="sym tf k setup liq trend time side rr risk R rnd".split()); R.to_pickle(DATA / "arh" / "hvyli_R.pkl")
    R["grp"] = np.where(R.sym.isin(["XAU", "QQQ"]), "фонд", "крипта"); R["d"] = R.R - R.rnd
    def f(g):
        w = g.groupby(g.time.dt.to_period("W")).d.agg(["sum", "size"]); m = g.d.mean(); n = len(w)   # похибка за тижнями
        se = np.sqrt((((w["sum"] - m * w["size"]) ** 2).sum()) * n / max(n - 1, 1)) / len(g)
        return pd.Series(dict(n=len(g), win=(g.R > 0).mean() * 100, rr=g.rr.median(), R=g.R.mean(), rnd=g.rnd.mean(), d=m, t=m / se if se else 0,
                              R_do2026=g.R[g.time < "2026"].mean(), R_2026=g.R[g.time >= "2026"].mean()))
    G = pd.concat([R.assign(filt="усі"), R[R.liq].assign(filt="ліквідність"), R[R.liq & R.trend].assign(filt="ліквідність+EMA200")])
    T = G.groupby(["grp", "tf", "k", "setup", "filt"]).apply(f, include_groups=False).round(3).reset_index()
    T.to_csv(DATA.parent / "docs" / "hvyli_test.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print(len(R), "угод;", len(T), "комбінацій")
    print("Без фільтра за TF і типом:\n", R.groupby(["grp", "tf", "setup"]).agg(n=("R", "size"), win=("R", lambda x: (x > 0).mean() * 100), R=("R", "mean"), rnd=("rnd", "mean")).round(3).to_string())
    print("\nЛише зі зняттям ліквідності:\n", R[R.liq].groupby(["grp", "tf", "setup"]).agg(n=("R", "size"), win=("R", lambda x: (x > 0).mean() * 100), R=("R", "mean"), rnd=("rnd", "mean")).round(3).to_string())
    print("\nНайкращі за t (n>=80):\n", T[T.n >= 80].sort_values("t", ascending=False).head(12).to_string())
