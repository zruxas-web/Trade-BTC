"""Дослід 11: чи тримається найкраща клітинка r10 (A0.5 >= 0.716) на 12 інших монетах та з іншими зернами моделі."""
from r10 import *
if __name__ == "__main__":
    d = pd.concat(map(jobr, CRYPTO + XC)).sort_values("_t", kind="stable").reset_index(drop=True); ca = [x for x in d if x[0] != "_" and x not in DROP]; X = d[ca].to_numpy("float32"); y = (d["_g0.5"] > 0).to_numpy(int); a = pd.Timestamp("2024-07-01")
    P1, P2 = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for b in list(pd.date_range("2024-11-01", "2026-07-01", freq="4MS")) + [LOCK, pd.Timestamp("2026-12-28")]:
        te = ((d._t >= a) & (d._t < b)).to_numpy(); tr = (d._t < a - pd.Timedelta(hours=26)).to_numpy()
        for P_, sd in ((P1, range(4)), (P2, range(10, 14))): P_[te] = np.mean([GB(max_iter=150, learning_rate=.03, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=20, max_features=.3, random_state=s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in sd], 0)
        a = b
    c = d._n.map({**{k: .0012 for k in XC}, **COST}).to_numpy() / d._r.to_numpy(); per = np.where(d._t < "2026-01-01", 0, np.where(d._t < LOCK, 1, 2)); G0 = d["_g0.5"].to_numpy()
    for nm, P_ in (("зерна 0-3", P1), ("зерна 10-13", P2)):
        for g, L in (("4 монети", CRYPTO), ("12 інших", XC)):
            for thr in (.70, .716, .73):
                o = f"{nm} {g} >={thr}"
                for j in range(3):
                    k = thin(d, np.where((per == j) & np.isfinite(P_) & d._n.isin(L).to_numpy() & (c < .13), P_, -9), thr, .5)
                    if len(k): o += f" | {('07.24-12.25','01-08.26','09-12.26')[j]} n={len(k)} {100*(G0[k]>0).mean():.0f}% {(G0[k]-c[k]).mean():+.3f} днів {d._t.iloc[k].dt.normalize().nunique()}"
                print(o)
