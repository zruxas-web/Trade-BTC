#!/usr/bin/env python3
"""Кілька таймфреймів разом: сигнал tekhnika.py на 1h / 4h / 1D, потім злам структури (BOS/CHoCH) у той самий бік на 15m.
Вхід: наступна 15m свічка, стоп за край між сигналом і зламом, ціль 2R і 3R. Порівняння: випадковий 15m злам у той самий бік поруч (той самий стоп у %).
Результат: docs/tekhnika_mtf.csv"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr, structure
from tekhnika import syhnaly
AGG = {"open": "first", "high": "max", "low": "min", "close": "last"}; BARS = {"1h": 4, "4h": 16, "1D": 96}; HOLD = 3000


def res(H, L, C, i, e, r, tp, cost):
    h, l = H[i:i + HOLD], L[i:i + HOLD]; x, y = l <= e - r, h >= e + tp * r
    ks, kt = (int(v.argmax()) if v.any() else 10**9 for v in (x, y))
    return (-1 if ks <= kt and ks < 10**9 else tp if kt < 10**9 else (C[min(i + HOLD, len(C)) - 1] - e) / r) - cost * abs(e) / r


def run(sym):
    d5 = pd.read_pickle(DATA / "arh" / f"{sym}.pkl"); d = d5.resample("15min").agg(AGG).dropna(); o, h, l, c = (d[x].to_numpy() for x in AGG); N = len(d)
    ev = np.sign(structure(h, l, c)["ev"]); a = atr(h, l, c); V = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}; rows = []; rng = np.random.default_rng(1); cost = .0004 if sym in ("XAU", "QQQ") else .001
    E = {s: np.flatnonzero(ev == s) for s in (1, -1)}
    for tf, nb in BARS.items():
        D = d5.resample(tf).agg(AGG).dropna()
        if len(D) < 120: continue
        T = D.index + pd.Timedelta(tf); seen = set()
        for i, vid, s, y, st, n in syhnaly(*(D[x].to_numpy() for x in ("high", "low", "close"))):
            j0 = d.index.searchsorted(T[i]); k = np.searchsorted(E[s], j0)                       # перший злам після закриття старшої свічки
            if k >= len(E[s]) or E[s][k] > j0 + 2 * nb or E[s][k] >= N - 2 or j0 < 1000: continue
            j = E[s][k]; O, H, L, C = V[s]; lo = min(L[max(0, j0 - nb):j + 1].min(), y * s); e = O[j + 1]; r = e - lo + .3 * a[j]
            if r <= 0 or (vid, s, j) in seen: continue
            seen.add((vid, s, j)); q = r / abs(e); m = E[s][(E[s] > j - 3000) & (E[s] < min(N - 2, j + 3000))]; b = rng.choice(m, 6)
            for tp in (2, 3): rows.append((sym, tf, vid, s, tp, d.index[j], q, res(H, L, C, j + 1, e, r, tp, cost), np.mean([res(H, L, C, x + 1, O[x + 1], q * abs(O[x + 1]), tp, cost) for x in b])))
    return rows


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if not p.stem.startswith("_") and p.stem != "hvyli_R")
    with Pool(4) as p: R = pd.DataFrame([r for x in p.imap_unordered(run, syms) for r in x], columns="sym tf vid s tp time q R rnd".split()); R["d"] = R.R - R.rnd
    def stat(g):
        w = g.groupby(g.time.dt.to_period("W")).d.agg(["sum", "size"]); n = len(w); m = g.d.mean(); se = np.sqrt(((w["sum"] - m * w["size"]) ** 2).sum() * n / max(n - 1, 1)) / len(g)
        y = g.groupby(g.time.dt.year).d.mean(); z = g.groupby("sym").d.mean()
        return pd.Series(dict(n=len(g), win=100 * (g.R > 0).mean(), stop=100 * g.q.median(), R=g.R.mean(), rnd=g.rnd.mean(), d=m, t=m / max(se, 1e-9), rokiv_plus=f"{(y > 0).sum()}/{len(y)}", monet_plus=f"{(z > 0).sum()}/{len(z)}"))
    T = R.groupby(["vid", "tf", "tp"]).apply(stat, include_groups=False); num = [x for x in T if "plus" not in x]; T[num] = T[num].astype(float).round(3); T.to_csv(DATA.parent / "docs" / "tekhnika_mtf.csv"); print(T.to_string())
