"""Дослід 7: як наживо: без обсягу ринкових покупок (на OKX його немає), перевірка 09-12.2026 і на Binance, і на OKX."""
from r5 import *
from okx import candles
DROP = ("dl1", "dl4", "dl16", "b_dl4")
def fit(base, c, y, upto):
    tr = np.flatnonzero((base._t < upto - pd.Timedelta(hours=26)).to_numpy()); X = base[c].to_numpy("float32"); M = []
    for s in range(3):
        q = np.random.default_rng(s).choice(tr, min(500_000, len(tr)), replace=False)
        M.append(GB(max_iter=200, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=20, max_features=.3, random_state=s).fit(X[q], y[q]))
    return M
prob = lambda M, X: sum(m.predict_proba(X)[:, 1] for m in M) / len(M)
def show(T, per):
    cr = T._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / T._rk.to_numpy(); p = T.p.to_numpy()
    for thr in (.716, .731, .741, .753):
        for nm in ("lim", "mkt0", "mkt15"):
            k = thin(T, np.where(np.isfinite(p) & (cr < .06), p, -9), thr, nm); G = T[f"_g{nm}"].to_numpy()[k]; f = np.isfinite(G)
            if f.sum() < 5: continue
            if nm == "lim": A = np.array([MK[x] for x in T._n.iloc[k]]); R = G - np.where(G > 0, A[:, 0], A[:, 1]) / T._rk.to_numpy()[k]
            else: R = G - T._n.map(COST).to_numpy()[k] / T[f"_r{nm}"].to_numpy()[k]
            n = f.sum(); w = (G[f] > 0).mean(); print(f"{per} p>={thr} {nm:5s} n={n:5d} WR {w*100:.1f}±{196*(w*(1-w)/n)**.5:.0f} брудн {G[f].mean():+.3f} НЕТТО {R[f].mean():+.3f}")
if __name__ == "__main__":
    base = pool(CRYPTO + XC); c = [x for x in base if x[0] != "_" and x not in DROP]; y = (base["_g0.5"] > 0).to_numpy(int)
    T = pd.concat(map(job5, CRYPTO)).sort_values("_t", kind="stable").reset_index(drop=True); X = T[c].to_numpy("float32"); T["p"] = np.nan; a = pd.Timestamp("2024-07-01")
    D = {n: candles(n, 270) for n in CRYPTO}; K = pd.concat([job5(n, D) for n in CRYPTO]).sort_values("_t", kind="stable").reset_index(drop=True); K = K[K._t < "2026-12-26"].reset_index(drop=True)
    for b in list(pd.date_range("2024-11-01", "2026-07-01", freq="4MS")) + [LOCK, pd.Timestamp("2026-12-28")]:
        M = fit(base, c, y, a); te = ((T._t >= a) & (T._t < b)).to_numpy(); T.loc[te, "p"] = prob(M, X[te]); a0, a = a, b
    K["p"] = prob(M, K[c].to_numpy("float32")); L = T._t >= LOCK
    kp = lambda d: d[[x for x in d if x[0] == "_"] + ["p"]].to_pickle; kp(T)("/tmp/claude-0/s/599421155758/scratchpad/T7.pkl"); kp(K)("/tmp/claude-0/s/599421155758/scratchpad/K7.pkl")
    show(T[~L].reset_index(drop=True), "до 09.2026 Binance"); show(T[L].reset_index(drop=True), "09-12.2026 Binance"); show(K[K._t >= LOCK].reset_index(drop=True), "09-12.2026 OKX")
    z = T[L].merge(K, on=["_t", "_n", "_s"]); print("збіг оцінки Binance/OKX: пар", len(z), "кореляція %.3f" % z.p_x.corr(z.p_y), "медіанна різниця %.3f" % (z.p_x - z.p_y).abs().median())
