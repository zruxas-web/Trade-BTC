"""Дослід 13: стійкість варіанта «RSI + жовта лінія на 4h за EMA200 / трендом D1»: сусідні параметри, роки, сторони, нові монети, випадковий вхід за тих самих умов."""
from r12 import *
NEW = ["SHIB", "WLD", "ENA", "WIF"]
for x in NEW: C[x] = .0013
CACHE = {}
def data(n):
    if n not in CACHE: CACHE[n] = build(n, 240, long_hist(ROOT / LONG[n]).resample("240min").agg(AGG).dropna() if n in LONG else None)
    return CACHE[n]
def run(n, zone, trend, tp, el=200, off=0, rnd=False):
    out = []
    for sg, s in data(n).items():
        N = len(s.c); i = np.arange(N); P = pd.Series; r = s.rsi; ma = P(r).rolling(14).mean().to_numpy(); sh = lambda x: np.r_[np.nan, x[:-1]]; T = {"EMA": s.c > ewm(s.c, 2 / (el + 1)), "D1": s.tD > 0, "обидва": (s.c > ewm(s.c, 2 / (el + 1))) & (s.tD > 0), "без": np.ones(N, bool)}[trend]
        m = T & ((i % 3 == off) if rnd else (r > ma) & (sh(r) <= sh(ma)) & (P(r).rolling(20).min().to_numpy() <= zone))
        q = np.flatnonzero(m & (i > 220) & (i < N - 3)); st = np.minimum(P(s.l).rolling(20).min().to_numpy()[q] - .15 * s.atr[q], s.c[q] - s.atr[q])
        _, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 120, 0.); k, b = [], -1
        for j in range(len(q)):
            if q[j] >= b and G[j] == G[j]: k.append(j); b = X[j]
        k = np.array(k, int)
        if len(k): e = np.abs(s.o[q[k] + 1]); out.append(pd.DataFrame({"n": n, "sg": sg, "t": s.idx[q[k]], "g": G[k], "net": G[k] - (C[n] + .0003 * (X[k] - q[k]) / 6 * (sg == 1)) * e / np.abs(s.o[q[k] + 1] - st[k])}))
    return pd.concat(out) if out else pd.DataFrame(columns=["n", "sg", "t", "g", "net"])
f = lambda x: f"{(x.g>0).mean()*100:3.0f}%/{x.net.mean():+.2f}/n{len(x)}" if len(x) else "-"
if __name__ == "__main__":
    G = {"4 монети": CRYPTO, "8 інших": ALT, "4 НОВІ": NEW, "BTC 2020-22": ["BTC(2019+)"]}
    def allr(*a, **k): 
        o = {g: pd.concat([run(n, *a, **k) for n in L]) for g, L in G.items()}; o["BTC 2020-22"] = o["BTC 2020-22"][o["BTC 2020-22"].t < "2023"]; return o
    for tp in (.5, 1., 2.):
        print(f"\n== ціль {tp}R ==")
        for nm, a, k in (("зона30 EMA200", (30, "EMA", tp), {}), ("зона33 EMA200", (33, "EMA", tp), {}), ("зона36 EMA200", (36, "EMA", tp), {}), ("зона27 EMA200", (27, "EMA", tp), {}), ("зона30 EMA100", (30, "EMA", tp, 100), {}), ("зона30 EMA300", (30, "EMA", tp, 300), {}), ("зона30 тренд D1", (30, "D1", tp), {}), ("зона36 тренд D1", (36, "D1", tp), {}), ("зона36 обидва", (36, "обидва", tp), {}), ("ВИПАДКОВО EMA200", (30, "EMA", tp), {"rnd": True})):
            o = allr(*a, **k); z = pd.concat([o[g] for g in o]); print(f"{nm:18s}", " | ".join(f"{g} {f(x)}" for g, x in o.items()), "| лонг", f(z[z.sg == 1]), "| шорт", f(z[z.sg == -1]))
    for tp in (.5, 2.):
        z = pd.concat(allr(33, "EMA", tp).values()); r = pd.concat(allr(30, "EMA", tp, rnd=True).values())
        for sg in (1, -1): print(f"зона33 EMA200 {tp}R", "ЛОНГ" if sg == 1 else "ШОРТ", " ".join(f"{y}: {f(z[(z.sg==sg)&(z.t.dt.year==y)])} (випадк {f(r[(r.sg==sg)&(r.t.dt.year==y)])})" for y in range(2020, 2027)))
        z["нед"] = z.t.dt.to_period("W"); w = z.groupby("нед").net.mean(); print(f"  тижнів {len(w)}, середнє за тижнями {w.mean():+.3f} ± {1.96*w.std()/len(w)**.5:.3f}")
