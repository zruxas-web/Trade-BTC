"""Дослід 1: чи дає кожен елемент перевагу сам і в поєднанні? Вхід наступним баром, стоп за зняттям."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from engine import *
from concurrent.futures import ProcessPoolExecutor
def job(a):
    n, tf = a; S = build(n, tf); rows = []
    for sg, s in S.items():
        N = len(s.c); i = np.arange(N); base = (i > 3000 * 5 // tf // 3) & (i < N - 2) & (s.idx < LOCK)
        lowk = pd.Series(s.l).rolling(8).min().to_numpy()
        C = {"випадково": (i % 7 == 0), "зняття": s.age <= 2, "зняття+патерн": (s.age <= 3) & (s.pat > 0),
             "зняття+див": (s.age <= 3) & (s.div > 3), "зняття+див+патерн": (s.age <= 3) & (s.div > 3) & (s.pat > 0),
             "див+патерн": (s.div > 3) & (s.pat > 0), "зняття+CHoCH": (s.age < 40) & (s.choch == 0),
             "зняття+CHoCH+FVG": (s.age < 40) & (s.choch <= 3) & (s.fage <= 1), "зняття+FVG": (s.age < 20) & (s.fage == 0),
             "зн+CHoCH+тап FVG": (s.age < 60) & (s.choch < 40) & (s.fage > 1) & (s.fage < 40) & (s.l <= s.ft) & (s.c > s.fb),
             "тренд+тап FVG+патерн": (s.t4 > 0) & (s.t1 >= 0) & (s.fage > 1) & (s.fage < 40) & (s.l <= s.ft) & (s.pat > 0)}
        for nm, m in C.items():
            for tr in ("усі", "за H4"):
                q = np.flatnonzero(m & base & ((s.t4 > 0) if tr == "за H4" else True))
                st = np.minimum(lowk[q], np.where(s.age[q] < 9999, s.slow[q], np.inf)) - .15 * s.atr[q]
                rk = (s.c[q] - st) / s.atr[q]; ok = (rk > .6) & (rk < 5); q, st = q[ok], st[ok]
                for tp in (.6, 1., 2.):
                    R, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 12 * 60 // tf, COST[n])
                    keep, busy = [], -1
                    for j in range(len(q)):
                        if q[j] >= busy: keep.append(j); busy = X[j]
                    k = np.array(keep, int)
                    rows.append((n, tf, nm, tr, tp, len(k), (G[k] > 0).sum(), G[k].sum(), R[k].sum()))
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: r = sum(ex.map(job, [(n, tf) for n in CRYPTO + FUND for tf in (5, 15)]), [])
    r = pd.DataFrame(r, columns=["inst", "tf", "setup", "trend", "tp", "n", "w", "g", "net"]); r["grp"] = np.where(r.inst.isin(CRYPTO), "крипто", "фонд")
    g = r.groupby(["grp", "tf", "tp", "setup", "trend"], sort=False)[["n", "w", "g", "net"]].sum(); g["wr"] = 100 * g.w / g.n; g["gross"] = g.g / g.n; g["netR"] = g.net / g.n
    pd.set_option("display.width", 220, "display.max_rows", 999)
    print(g[["n", "wr", "gross", "netR"]].unstack("tp").round(3).to_string())
