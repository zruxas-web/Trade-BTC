"""Дослід 4: більший пул для навчання + ансамбль. Оцінка лише на цільових інструментах, walk-forward."""
from r3 import *
import r3
XC = ["ETH", "SOL", "XRP", "DOGE", "LINK", "AVAX", "SUI", "SHIB", "WLD", "NEAR", "ENA", "WIF"]; XF = ["SPY", "TSLA", "NVDA", "XPT", "XPD"]
for k in XC: MK[k] = (.0004, .001)
for k in XF: MK[k] = (.0004, .0009)
SL, OFF = 4., .5
def one(a):
    n, tf = a; p = f"/tmp/claude-0/s/599421155758/scratchpad/p4_{n}_{tf}.pkl"
    try: return pd.read_pickle(p)
    except OSError: pass
    d = job3((n, tf, "BTC" if n in CRYPTO + XC else None, SL, OFF)); d.to_pickle(p); return d
def pool(L, tf=15):
    with ProcessPoolExecutor(3) as ex: d = pd.concat(ex.map(one, [(n, tf) for n in L]))
    return d.sort_values("_t", kind="stable").reset_index(drop=True)
def wf4(d, targets, tp, start, step=4, seeds=3, cap=500_000, end=LOCK):
    c = [x for x in d if x[0] != "_"]; X = d[c].to_numpy("float32"); y = (d[f"_g{tp}"] > 0).to_numpy(int); t = d._t; tg = d._n.isin(targets).to_numpy(); p = np.full(len(d), np.nan); a = start
    while a < end:
        b = min(a + pd.DateOffset(months=step), end); tr = np.flatnonzero((t < a - pd.Timedelta(hours=26)).to_numpy()); te = np.flatnonzero(((t >= a) & (t < b)).to_numpy() & tg); z = 0
        for s in range(seeds):
            q = np.random.default_rng(s).choice(tr, min(cap, len(tr)), replace=False)
            m = GB(max_iter=200, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=20, max_features=.3, random_state=s).fit(X[q], y[q]); z = z + m.predict_proba(X[te])[:, 1]
        p[te] = z / seeds; a = b; print(a.date(), len(tr), flush=True)
    return p
def report(d, p, tp, fr=(1, .05, .02, .01, .005, .0025), masks=None):
    G, R = d[f"_g{tp}"].to_numpy(), net(d, tp); cr = d._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / d._rk.to_numpy(); ok = np.isfinite(p)
    for nm, m in (("усі", ok), ("витрати<6%R", ok & (cr < .06)), ("витрати<6%+будні 7-20", ok & (cr < .06) & d.hour.between(7, 20).to_numpy() & (d.dow < 5).to_numpy())):
        for f in fr:
            thr = np.quantile(p[m], 1 - f); k = thin(d, np.where(m, p, -9), thr, tp)
            if len(k) < 8: continue
            q = d.iloc[k]; w = G[k] > 0; Z = pd.Series(R[k]).groupby(q._t.dt.to_period("Q").astype(str).to_numpy()).agg(["size", "mean"]); I = pd.DataFrame({"w": w, "n": q._n.to_numpy()}).groupby("n").w.agg(["size", "mean"])
            print(f"TP{tp} {nm:22s} топ{100*f:6.2f}% p>{thr:.3f} n={len(k):5d} WR {w.mean()*100:5.1f} брудн {G[k].mean():+.3f} НЕТТО {R[k].mean():+.3f} | " + " ".join(f"{a[2:]}:{int(b['size'])}/{b['mean']:+.2f}" for a, b in Z.iterrows()) + " | " + " ".join(f"{a}:{int(b['size'])}/{b['mean']*100:.0f}%" for a, b in I.iterrows()))
if __name__ == "__main__":
    g = sys.argv[1]; tp = float(sys.argv[2]); tp = 1. if tp == 1 else tp
    if g == "крипто": L, T, st = CRYPTO + XC, CRYPTO, pd.Timestamp("2024-07-01")
    elif g == "фонд": L, T, st = FUND + XF, FUND, pd.Timestamp("2026-05-01")
    else: L, T, st = FUND + XF + CRYPTO + XC, FUND, pd.Timestamp("2026-02-01")
    d = pool(L); d = d[d._t < LOCK].reset_index(drop=True); print(g, len(d), flush=True)
    p = wf4(d, T, tp, st, step=4 if g == "крипто" else 2); d.drop(columns=[c for c in d if c[0] != "_" and c not in ("hour", "dow")]).assign(p=p)[np.isfinite(p)].to_pickle(f"/tmp/claude-0/s/599421155758/scratchpad/pred_{g}_{tp}.pkl")
    report(d, p, tp)
