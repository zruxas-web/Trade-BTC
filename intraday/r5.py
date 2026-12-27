"""Дослід 5: стійкість крипто-моделі до способу входу. Кандидати ВСІ (і незаповнені ліміти), модель та сама (вчиться на заповнених)."""
from r4 import *
def job5(n, data=None):
    g = data or {}; S = build(n, 15, g.get(n)); q = build("BTC", 15, g.get("BTC"))[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    ref = {f"r{k}": (q.c - sh(q.c, k)) / q.atr / k ** .5 for k in KS} | {"t4": q.t4, "dl4": pd.Series(q.dlt).rolling(4).mean().to_numpy(), "_i": q.idx}
    out = []
    for sg, s in S.items():
        N = len(s.c); F = feats(s, ref); i = np.arange(N)
        ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft))
        q = np.flatnonzero(ev & (i > 4000 // 15 * 5) & (i < N - 8)); lowk = pd.Series(s.l).rolling(12).min().to_numpy()
        st = np.minimum(lowk[q] - .15 * s.atr[q], s.c[q] - SL * s.atr[q]); ok = s.c[q] - st < 9 * s.atr[q]; q, st = q[ok], st[ok]; px = s.c[q] - OFF * s.atr[q]
        e = np.full(len(q), -1)
        for k in (3, 2, 1): e = np.where(s.l[q + k] < px, q + k, e)
        d = F.iloc[q].reset_index(drop=True); d["_t"], d["_n"], d["_s"], d["_q"] = s.idx[q], n, sg, q; d["_rk"] = (px - st) / np.abs(px); tp = np.full(len(q), .5); nan = np.full(len(q), np.nan)
        f = e > 0; g, x = nan.copy(), np.full(len(q), 3)
        _, G, X = simulate(s.o, s.h, s.l, s.c, e[f], np.minimum(px[f], s.o[e[f]]), st[f], tp[f], 96, 0.); g[f], x[f] = G, X - q[f]; d["_glim"], d["_xlim"] = g, x
        for nm, dl in (("mkt0", 1), ("mkt15", 2)):
            _, G, X = simulate(s.o, s.h, s.l, s.c, q + dl, nan, st, tp, 96, 0.); d["_g" + nm], d["_x" + nm] = G, X - q; d["_r" + nm] = (s.o[q + dl] - st) / np.abs(s.o[q + dl])
        out.append(d)
    return pd.concat(out)
if __name__ == "__main__":
    base = pool(CRYPTO + XC)
    with ProcessPoolExecutor(3) as ex: T = pd.concat(ex.map(job5, CRYPTO)).sort_values("_t", kind="stable").reset_index(drop=True)
    c = [x for x in base if x[0] != "_"]; Xb = base[c].to_numpy("float32"); y = (base["_g0.5"] > 0).to_numpy(int); p = np.full(len(T), np.nan); a = pd.Timestamp("2024-07-01")
    for b in list(pd.date_range("2024-11-01", "2026-07-01", freq="4MS")) + [LOCK, pd.Timestamp("2026-12-28")]:
        tr = np.flatnonzero((base._t < a - pd.Timedelta(hours=26)).to_numpy()); te = ((T._t >= a) & (T._t < b)).to_numpy(); z = 0
        for s in range(3):
            q = np.random.default_rng(s).choice(tr, min(500_000, len(tr)), replace=False)
            z = z + GB(max_iter=200, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=20, max_features=.3, random_state=s).fit(Xb[q], y[q]).predict_proba(T.loc[te, c].to_numpy("float32"))[:, 1]
        p[te] = z / 3; a = b
    cr = T._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / T._rk.to_numpy(); T["p"] = p; T["cr"] = cr
    T.drop(columns=[x for x in c]).to_pickle("/tmp/claude-0/s/599421155758/scratchpad/r5.pkl")
    lock = (T._t >= LOCK).to_numpy()
    for per, m0 in (("до 09.2026", ~lock), ("09-12.2026", lock)):
        for thr in (0, .716, .741):
            for nm in ("lim", "mkt0", "mkt15"):
                m = np.isfinite(p) & (cr < .06) & m0; k = thin(T, np.where(m, p, -9), thr, nm); G = T[f"_g{nm}"].to_numpy()[k]; f = np.isfinite(G)
                if nm == "lim": A = np.array([MK[x] for x in T._n.iloc[k]]); R = G - np.where(G > 0, A[:, 0], A[:, 1]) / T._rk.to_numpy()[k]
                else: R = G - T._n.map(COST).to_numpy()[k] / T[f"_r{nm}"].to_numpy()[k]
                n = f.sum(); w = (G[f] > 0).mean(); print(f"{per} p>={thr} {nm:5s} сигналів {len(k):5d} угод {n:5d} WR {w*100:.1f}±{196*(w*(1-w)/n)**.5:.0f} брудн {G[f].mean():+.3f} НЕТТО {R[f].mean():+.3f}")
