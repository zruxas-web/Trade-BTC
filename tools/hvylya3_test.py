#!/usr/bin/env python3
"""Перевірка схеми «хвиля 3» з конспекту на історії (data/arh). Результат: docs/hvylya3_test.csv
Входи: L618 / L50 лімітка на 61.8% / 50% хвилі 1; ZLAM: закриття за b після abc у хвилі 2 (вхід наступна свічка).
Стоп: C (за початком хвилі 1) або W2 (за низом хвилі 2). 70% на 161.8, 30% на 227.2. Витрати 0.10% на коло.
Порівняння: випадковий вхід тієї ж монети з тим самим напрямком і відстанями."""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr
from hvylya3 import kandydaty, ok_ctx, FIB
MAIN, FOND = ["BTC", "ZEC", "SOL"], ["XAU", "QQQ"]; COST, HOLD, NR = .001, 1500, 6


def res(o, h, l, c, i, e, stop, tg):
    """Ціни вже у знаку лонга. Стоп і ціль в одній свічці = стоп."""
    j = min(i + HOLD, len(o)); H, L = h[i:j], l[i:j]; x = L <= stop; ks = int(x.argmax()) if x.any() else 10**9; R = 0
    for t, w in tg:
        y = H >= t; kt = int(y.argmax()) if y.any() else 10**9
        R += w * ((stop if ks <= kt else t) if min(ks, kt) < 10**9 else c[j - 1])
    return (R - e) / (e - stop) - COST * abs(e) / (e - stop)


def run(job):
    sym, tf, k = job; d = pd.read_pickle(DATA / "arh" / f"{sym}.pkl")
    if tf != "5min": d = d.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    o, h, l, c = (d[x].to_numpy() for x in ("open", "high", "low", "close")); a = atr(h, l, c); N = len(d); rng = np.random.default_rng(3); rows = []
    V = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}
    for z in kandydaty(h, l, c, k):
        if z["i0"] < 300 or z["t"] >= N - 2: continue
        O, H, L, C = V[z["s"]]; p0, W, m = z["p0"], z["L"], .1 * a[z["t"]]; tg = [(p0 + f * W, w) for f, w in FIB["tp"]]; E = []
        for name, f in (("L618", .382), ("L50", .5)):
            lim = p0 + f * W; i = z["t"] + 1; end = min(N - 1, z["i1"] + 600)
            if L[z["i1"] + 1:i].min(initial=9e18) <= p0 + (1 - FIB["max"]) * W: continue        # рахунок уже зламано до підтвердження
            seg_f = L[i:end] <= lim; seg_x = H[i:end] > z["p1"]
            jf = int(seg_f.argmax()) if seg_f.any() else 10**9; jx = int(seg_x.argmax()) if seg_x.any() else 10**9
            if jf == 10**9 or jx < jf: continue
            i += jf; e = min(O[i], lim)
            if e > p0: E.append((name, "C", i, e, p0 - m))
        if z["conf"] is not None and z["conf"] < N - 2:
            i = z["conf"] + 1; E += [("ZLAM", "C", i, O[i], p0 - m), ("ZLAM", "W2", i, O[i], z["lo"] - m)]
        for name, st, i, e, stop in E:
            rk = e - stop
            if rk <= 0 or e >= z["p1"] + .3 * W: continue
            q = rk / abs(e); mult = [((t - e) / rk, w) for t, w in tg]; rr = []
            for x in rng.integers(max(300, i - 3000), min(N - 2, i + 3000), NR):
                e2 = O[x]; r2 = q * abs(e2); rr.append(res(O, H, L, C, x, e2, e2 - r2, [(e2 + u * r2, w) for u, w in mult]))
            rows.append((sym, tf, k, name, st, z["s"], ok_ctx(z), z["w1"] in (5, 7, 9), d.index[i], q, mult[0][0], res(O, H, L, C, i, e, stop, tg), np.mean(rr)))
    return rows


def stat(g):
    w = g.groupby([g.time.dt.to_period("W")]).agg(d=("d", "sum"), R=("R", "sum"), n=("d", "size")); n = len(w)
    se = lambda x, m: np.sqrt(((w[x] - m * w.n) ** 2).sum() * n / max(n - 1, 1)) / len(g)
    return pd.Series(dict(n=len(g), win=100 * (g.R > 0).mean(), RR=g.rr.median(), stop=100 * g.q.median(), R=g.R.mean(), pm=1.96 * se("R", g.R.mean()), rnd=g.rnd.mean(), d=g.d.mean(), t=g.d.mean() / max(se("d", g.d.mean()), 1e-9)))


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if p.stem != "hvyli_R" and not p.stem.startswith("_"))
    with Pool(4) as p: R = [r for x in p.imap_unordered(run, [(s, t, k) for t in ("5min", "15min", "1h", "4h") for s in syms for k in (3, 5)]) for r in x]
    R = pd.DataFrame(R, columns="sym tf k vhid stop_za s ctx w5 time q rr R rnd".split()); R["d"] = R.R - R.rnd; R.to_pickle(DATA / "arh" / "_hvylya3_R.pkl")
    R["grp"] = np.select([R.sym.isin(MAIN), R.sym.isin(FOND)], ["твої монети", "фонд"], "інші монети")
    F = {"усі 1-2": R, "+ 5 хвиль і ABC": R[R.ctx], "+ хвиля 1 з п'яти": R[R.w5], "повна схема": R[R.ctx & R.w5]}
    T = pd.concat([g.groupby(["grp", "tf", "vhid", "stop_za"]).apply(stat, include_groups=False).assign(filt=n) for n, g in F.items()]).reset_index()
    T.round(3).to_csv(DATA.parent / "docs" / "hvylya3_test.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400); print(len(R), "угод", syms)
    for n in F: print("\n##", n); print(T[(T.filt == n) & (T.tf != "5min") & (T.grp != "фонд") | (T.filt == n) & (n == "повна схема")].drop(columns="filt").round(2).to_string(index=False))
