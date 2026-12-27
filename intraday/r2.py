"""Дослід 2: ML-фільтр якості входів. Навчання лише на минулому (walk-forward по кварталу, з відступом), дані до LOCK."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from engine import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier as GB
KS = (1, 4, 16, 48, 96)
def feats(s, ref=None):
    c, a = s.c, s.atr; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; P = pd.Series
    f = {f"r{k}": (c - sh(c, k)) / a / k ** .5 for k in KS}
    f |= {"rsi": s.rsi, "rsi4": sh(s.rsi, 4), "div": s.div, "age": np.minimum(s.age, 99), "choch": np.minimum(s.choch, 99), "fage": np.minimum(s.fage, 99),
          "f3": s.f3, "fsz": s.fsz, "ftd": (c - s.ft) / a, "fbd": (c - s.fb) / a, "sweepd": (c - s.slow) / a, "nsw": np.array([bin(x).count("1") for x in s.mask]) * (s.age < 20),
          "pd": ((s.mask & 1) > 0) & (s.age < 20), "t1": s.t1, "t4": s.t4, "tD": s.tD, "d4": s.d4 / s.atrp, "hour": s.hour, "dow": s.dow, "vr": s.vr, "vol": s.vol, "atrp": s.atrp,
          "dl1": s.dlt, "dl4": P(s.dlt).rolling(4).mean().to_numpy(), "dl16": P(s.dlt).rolling(16).mean().to_numpy(), "vr4": P(s.vr).rolling(4).mean().to_numpy()}
    r = np.maximum(s.h - s.l, 1e-12); f |= {"lw": (np.minimum(s.o, c) - s.l) / r, "uw": (s.h - np.maximum(s.o, c)) / r, "rng": r / a}
    for b in range(5): f[f"p{b}"] = (s.pat >> b) & 1
    for j, nm in enumerate(("D", "As", "Ln", "W", "h1", "h4")):
        f["dn" + nm] = np.clip((c - s.L[:, j]) / a, -20, 20); f["up" + nm] = np.clip((s.U[:, j] - c) / a, -20, 20)
    for k in (20, 50, 200): f[f"e{k}"] = (c - ewm(c, 2 / (k + 1))) / a
    lo, hi = P(s.l).rolling(48).min().to_numpy(), P(s.h).rolling(48).max().to_numpy(); f["pos48"] = (c - lo) / np.maximum(hi - lo, 1e-12)
    day = s.idx.normalize(); w = s.vr + 1e-9; g = P(c * w).groupby(day).cumsum() / P(w).groupby(day).cumsum(); f["vwap"] = (c - g.to_numpy()) / a
    if ref is not None:
        z = pd.DataFrame({k: v for k, v in ref.items()}).set_index(ref["_i"]).drop(columns="_i").reindex(s.idx)
        for k in z: f["b_" + k] = s.sg * z[k].to_numpy()
    f["sg"] = np.full(len(c), s.sg)
    return pd.DataFrame(f).astype("float32")
def job(a):
    n, tf, refn, slk = a; S = build(n, tf); ref = None
    if refn:
        q = build(refn, tf)[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
        ref = {f"r{k}": (q.c - sh(q.c, k)) / q.atr / k ** .5 for k in KS} | {"t4": q.t4, "dl4": pd.Series(q.dlt).rolling(4).mean().to_numpy(), "_i": q.idx}
    out = []
    for sg, s in S.items():
        N = len(s.c); F = feats(s, ref); i = np.arange(N)
        ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft))
        q = np.flatnonzero(ev & (i > 4000 // tf * 5) & (i < N - 3)); lowk = pd.Series(s.l).rolling(12).min().to_numpy()
        st = np.minimum(lowk[q] - .15 * s.atr[q], s.c[q] - slk * s.atr[q]); ok = (s.c[q] - st) < 7 * s.atr[q]; q, st = q[ok], st[ok]
        d = F.iloc[q].reset_index(drop=True); d["_t"], d["_n"], d["_s"], d["_q"] = s.idx[q], n, sg, q; d["_rk"] = (s.c[q] - st) / np.abs(s.c[q])
        for tp in (.5, .7, 1., 1.5):
            R, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 16 * 60 // tf, 0.)
            d[f"_g{tp}"], d[f"_x{tp}"] = G, X - q
        out.append(d)
    return pd.concat(out)
def dataset(grp, tf, slk=2.):
    p = f"/tmp/claude-0/s/599421155758/scratchpad/ds_{grp}_{tf}_{slk}.pkl"
    try: return pd.read_pickle(p)
    except OSError: pass
    L = CRYPTO if grp == "крипто" else FUND
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(job, [(n, tf, "BTC" if n in CRYPTO else None, slk) for n in L]))
    d = d.sort_values("_t").reset_index(drop=True); d.to_pickle(p); return d
def thin(d, p, thr, tp):
    """по одній угоді одночасно на інструмент"""
    k = np.flatnonzero(p >= thr); busy = {}; o = []
    for j in k:
        n, t = d._n.iat[j], d._q.iat[j]
        if t >= busy.get(n, -1): o.append(j); busy[n] = t + d[f"_x{tp}"].iat[j]
    return np.array(o, int)
def wf(d, tp, step=3, end=LOCK, start=None):
    X = d[[c for c in d if c[0] != "_"]]; y = (d[f"_g{tp}"] > 0).astype(int).to_numpy(); t = d._t; p = np.full(len(d), np.nan)
    a = start or (t.min() + (end - t.min()) * .4)
    while a < end:
        b = min(a + pd.DateOffset(months=step), end); tr = (t < a - pd.Timedelta(hours=24)).to_numpy(); te = ((t >= a) & (t < b)).to_numpy()
        if te.any():
            m = GB(max_iter=250, learning_rate=.03, max_leaf_nodes=15, min_samples_leaf=300, l2_regularization=10, max_features=.4, random_state=0).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
        a = b
    return p
if __name__ == "__main__":
    grp, tf = sys.argv[1], int(sys.argv[2]); d = dataset(grp, tf); d = d[d._t < LOCK].reset_index(drop=True)
    cx = d._n.map(COST).to_numpy() / d._rk.to_numpy(); cb = d._n.map({**COST, **BROKER}).to_numpy() / d._rk.to_numpy()
    print(grp, tf, "кандидатів", len(d), "медіана стопа %", round(100 * d._rk.median(), 3), flush=True)
    for tp in (.5, .7, 1., 1.5):
        p = wf(d, tp); G = d[f"_g{tp}"].to_numpy(); ok = np.isfinite(p)
        for f in (1, .1, .03, .01, .003):
            thr = np.nanquantile(p, 1 - f) if f < 1 else -1
            k = thin(d, np.where(ok, p, -9), thr, tp); w = (G[k] > 0).mean() * 100
            print(f"TP {tp}R топ {100*f:5.1f}%  n={len(k):6d}  WR {w:5.1f}%  брудн {G[k].mean():+.3f}R  біржа {(G[k]-cx[k]).mean():+.3f}R  брокер {(G[k]-cb[k]).mean():+.3f}R", flush=True)
