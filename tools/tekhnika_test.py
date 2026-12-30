#!/usr/bin/env python3
"""Перевірка tekhnika.py на історії (data/arh): вхід на наступній свічці, стоп зі скрипта, ціль 2R, витрати 0.10% (XAU, QQQ 0.04%).
Порівняння: випадковий вхід поруч у той самий бік. Результат: docs/tekhnika_test.csv"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr, ema
from tekhnika import syhnaly
HOLD, TP, NR = 500, 2, 5
AGG = {"open": "first", "high": "max", "low": "min", "close": "last"}


def res(O, H, L, C, i, r, cost):
    e = O[i]; h, l = H[i:i + HOLD], L[i:i + HOLD]; x, y = l <= e - r, h >= e + TP * r
    ks, kt = (int(v.argmax()) if v.any() else 10**9 for v in (x, y))
    return (-1 if ks <= kt and ks < 10**9 else TP if kt < 10**9 else (C[min(i + HOLD, len(C)) - 1] - e) / r) - cost * abs(e) / r


def run(job):
    sym, tf = job; d = pd.read_pickle(DATA / "arh" / f"{sym}.pkl")
    if tf != "5min": d = d.resample(tf).agg(AGG).dropna()
    o, h, l, c = (d[x].to_numpy() for x in AGG); N = len(d); rng = np.random.default_rng(5); cost = .0004 if sym in ("XAU", "QQQ") else .001
    if N < 600: return []
    e = ema(c, 200); V = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}; rows = []
    for i, vid, s, y, st, n in syhnaly(h, l, c):
        if i < 300 or i >= N - 2: continue
        r = (o[i + 1] - st) * s
        if r <= 0: continue
        q = r / o[i + 1]; b = [res(*V[s], x, q * o[x], cost) for x in rng.integers(max(300, i - 1500), min(N - 2, i + 1500), NR)]
        rows.append((sym, tf, vid, s, n, (c[i] > e[i]) == (s == 1), d.index[i], q, res(*V[s], i + 1, r, cost), np.mean(b)))
    return rows


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if not p.stem.startswith("_") and p.stem != "hvyli_R")
    with Pool(4) as p: R = [r for x in p.imap_unordered(run, [(s, t) for t in ("5min", "15min", "1h", "4h", "1D") for s in syms]) for r in x]
    R = pd.DataFrame(R, columns="sym tf vid s n tr time q R rnd".split()); R["d"] = R.R - R.rnd
    print({s: f"{g.time.min():%m.%Y}-{g.time.max():%m.%Y}" for s, g in R.groupby("sym")})
    def stat(g):
        w = g.groupby(g.time.dt.to_period("W")).d.agg(["sum", "size"]); n = len(w); m = g.d.mean()
        se = np.sqrt(((w["sum"] - m * w["size"]) ** 2).sum() * n / max(n - 1, 1)) / len(g)
        return pd.Series(dict(n=len(g), win=100 * (g.R > 0).mean(), stop=100 * g.q.median(), R=g.R.mean(), rnd=g.rnd.mean(), d=m, t=m / max(se, 1e-9)))
    T = pd.concat({"усі": R.groupby(["vid", "tf"]).apply(stat, include_groups=False), "за EMA200": R[R.tr].groupby(["vid", "tf"]).apply(stat, include_groups=False),
                   "проти EMA200": R[~R.tr].groupby(["vid", "tf"]).apply(stat, include_groups=False)}, names=["vybirka"]).round(3)
    T.to_csv(DATA.parent / "docs" / "tekhnika_test.csv"); print(T.to_string())
    print(R[R.vid == "наклонка"].assign(n=R.n.clip(upper=5)).groupby(["tf", "n"]).apply(stat, include_groups=False).round(3).to_string())
