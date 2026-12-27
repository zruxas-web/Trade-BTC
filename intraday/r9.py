"""Дослід 9: ідея користувача «RSI + жовта лінія». RSI(14) був у зоні (<=30), перетнув свою SMA(14) знизу вгору, лінія розвертається -> лонг. Шорт дзеркально.
Вхід відкриттям наступного бару, стоп за екстремум від початку зони, витрати тейкера (фонд: брокер)."""
from r3 import *
C = {**COST, **BROKER}; ALT = ["ETH", "SOL", "XRP", "DOGE", "LINK", "AVAX", "SUI", "NEAR"]
for x in ALT: C[x] = .0012
@njit(cache=True)
def rsi_exit(o, h, l, c, rsi, ma, e, stop, maxb):
    """вихід: RSI дійшов 70 або перетнув лінію вниз, будучи вище 50; або стоп"""
    n = len(e); G = np.full(n, np.nan); X = np.zeros(n, np.int64)
    for j in range(n):
        i = e[j]; p = o[i]; r = p - stop[j]
        if r <= 0: continue
        end = min(i + maxb, len(o) - 2); out = c[end]; x = end
        for k in range(i, end + 1):
            if l[k] <= stop[j]: out = min(stop[j], o[k]) if k > i else stop[j]; x = k; break
            if rsi[k] >= 70 or (rsi[k] < ma[k] and rsi[k - 1] >= ma[k - 1] and rsi[k] > 50): out = o[k + 1]; x = k; break
        G[j] = (out - p) / r; X[j] = x
    return G, X
def job(a):
    n, tf = a; out = []
    for sg, s in build(n, tf).items():
        N = len(s.c); i = np.arange(N); P = pd.Series; r = s.rsi; ma = P(r).rolling(14).mean().to_numpy(); r1, m1 = np.r_[np.nan, r[:-1]], np.r_[np.nan, ma[:-1]]
        lo = P(r).rolling(20).min().to_numpy(); cross = (r > ma) & (r1 <= m1); hot = i > 4000 // tf * 5; up = ma > m1; mlo = P(ma).rolling(10).min().to_numpy(); ex = P(s.l).rolling(20).min().to_numpy()
        w3 = np.zeros(N, bool); last = P(np.where(cross & (lo <= 30), i, np.nan)).ffill().to_numpy(); w3 = up & ~(ma[np.maximum(i - 1, 0)] > ma[np.maximum(i - 2, 0)]) & (i - last <= 10) & (r > ma)
        Z = {"випадковий вхід": i % 11 == 0, "1 зона30 + перетин": cross & (lo <= 30), "2 + лінія нижче 40": cross & (lo <= 30) & (ma < 40), "3 лінія теж розвернулась": w3, "4 зона25 + перетин": cross & (lo <= 25), "5 зона20 + перетин": cross & (lo <= 20),
             "6 =1 + за трендом H4": cross & (lo <= 30) & (s.t4 > 0), "7 =1 + проти тренду H4": cross & (lo <= 30) & (s.t4 < 0), "8 =1 + зняття ліквідності": cross & (lo <= 30) & (s.age < 20), "9 =1 + дивергенція": cross & (lo <= 30) & (P(s.div).rolling(10).max().to_numpy() > 3), "10 =1 + патерн": cross & (lo <= 30) & (s.pat > 0)}
        for nm, m in Z.items():
            q = np.flatnonzero(m & hot & (i < N - 3)); st = np.minimum(ex[q] - .15 * s.atr[q], s.c[q] - 1.0 * s.atr[q])
            for tp in (.5, 1., 2., 0.):
                if tp: _, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 1440 // tf, 0.)
                else: G, X = rsi_exit(s.o, s.h, s.l, s.c, r, ma, q + 1, st, 1440 // tf)
                keep, b = [], -1
                for j in range(len(q)):
                    if q[j] >= b and G[j] == G[j]: keep.append(j); b = X[j]
                k = np.array(keep, int)
                if len(k): out.append(pd.DataFrame({"n": n, "tf": tf, "sg": sg, "z": nm, "tp": tp, "t": s.idx[q[k]], "g": G[k], "net": G[k] - C[n] * s.o[q[k] + 1].__abs__() / (s.o[q[k] + 1] - st[k])}))
    return pd.concat(out)
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(job, [(n, tf) for n in CRYPTO + FUND + ALT for tf in (5, 15, 30)]))
    d["grp"] = np.where(d.n.isin(CRYPTO), "крипто", np.where(d.n.isin(FUND), "фонд", "інші монети")); d["per"] = np.where(d.t < "2026-01-01", "до 26", np.where(d.t < LOCK, "26.1-8", "26.9-12"))
    d.to_pickle("/tmp/claude-0/s/599421155758/scratchpad/r9.pkl"); f = lambda x: f"{(x.g>0).mean()*100:3.0f}%/{x.net.mean():+.2f}"; pd.set_option("display.width", 250, "display.max_columns", 30)
    for g in ("крипто", "інші монети", "фонд"):
        for tf in (5, 15, 30):
            x = d[(d.grp == g) & (d.tf == tf)]; y = x.groupby(["z", "tp"], sort=False)[["g", "net"]].apply(f).unstack(); y.columns = ["ціль 0.5R", "1R", "2R", "вихід за RSI"]; y["n(1R)"] = x[x.tp == 1].groupby("z").size(); print(f"\n{g} {tf}m  (плюсових/нетто R)\n", y.to_string())
    x = d[(d.grp == "крипто") & (d.tf == 15) & d.z.str.match("[1-9]")]; print("\nкрипто 15m за періодами, ціль 1R\n", x[x.tp == 1].groupby(["z", "per"], sort=False)[["g", "net"]].apply(f).unstack().to_string())
