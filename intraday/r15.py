"""Дослід 15: порівняння груп ознак. Однаковий walk-forward (півроку), вхід за ринком, поріг з 07.24-12.25 на 2 та 0.7 сигнала/день, далі без змін."""
from r7 import *
from sklearn.metrics import roc_auc_score
SP = "/tmp/claude-0/s/599421155758/scratchpad/"
def wfit(base, T, c, tgt="_g0.5", seeds=3, cap=350_000, leaf=15, folds=("2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-05-01", "2026-09-01", "2026-12-28"), sel=None):
    X, XT, y, t = base[c].to_numpy("float32"), T[c].to_numpy("float32"), (base[tgt] > 0).to_numpy(int), base._t; p = np.full(len(T), np.nan); F = [pd.Timestamp(x) for x in folds]
    for a, b in zip(F, F[1:]):
        tr = np.flatnonzero((t < a - pd.Timedelta(hours=26)).to_numpy() & (True if sel is None else sel)); te = ((T._t >= a) & (T._t < b)).to_numpy()
        p[te] = np.mean([GB(max_iter=200, learning_rate=.04, max_leaf_nodes=leaf, min_samples_leaf=500, l2_regularization=20, max_features=.3, random_state=s).fit(X[q], y[q]).predict_proba(XT[te])[:, 1] for s in range(seeds) for q in [np.random.default_rng(s).choice(tr, min(cap, len(tr)), replace=False)]], 0)
    return p
def evaluate(T, p, nm, rates=(2., .7), ex="mkt0", mask=None):
    cr = T._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / T._rk.to_numpy(); ok = np.isfinite(p) & (cr < .06) & (True if mask is None else mask); per = np.where(T._t < "2026-01-01", 0, np.where(T._t < LOCK, 1, 2)); D = (549, 243, 117); G = T[f"_g{ex}"].to_numpy(); C = T._n.map(COST).to_numpy() / T[f"_r{ex}"].to_numpy()
    o = f"{nm:22s} AUC " + "/".join(f"{roc_auc_score(G[m] > 0, p[m]):.3f}" for m in [ok & (per == j) & np.isfinite(G) for j in range(3)])
    for rt in rates:
        lo, hi = np.quantile(p[ok & (per == 0)], [.5, .9999])
        for _ in range(12):
            th = (lo + hi) / 2; n = len(thin(T, np.where(ok & (per == 0), p, -9), th, ex)) / D[0]; lo, hi = (th, hi) if n > rt else (lo, th)
        o += f" || {rt}/день:"
        for j in range(3):
            k = thin(T, np.where(ok & (per == j), p, -9), th, ex); k = k[np.isfinite(G[k])]; o += f" {len(k)/D[j]:.1f}/д {(G[k]>0).mean()*100:.0f}% {(G[k]-C[k]).mean():+.3f};" if len(k) > 5 else " -;"
    print(o, flush=True)
if __name__ == "__main__":
    base, T = pd.read_pickle(SP + "b14.pkl"), pd.read_pickle(SP + "T14.pkl"); cb = [x for x in base if x[0] not in "_" and x[:2] not in ("x_", "w_", "y_") and x not in DROP]; g = lambda a: [x for x in base if x[:2] in a]
    P = {}
    for nm, c in (("БАЗА", cb), ("+TA", cb + g(("x_",))), ("+ширина ринку", cb + g(("w_",))), ("+OI/фандинг", cb + g(("y_",))), ("+усе", cb + g(("x_", "w_", "y_")))):
        P[nm] = wfit(base, T, c); evaluate(T, P[nm], nm)
    P["середнє всіх"] = np.mean(list(P.values()), 0); evaluate(T, P["середнє всіх"], "середнє всіх"); pd.to_pickle(P, SP + "P15.pkl")
