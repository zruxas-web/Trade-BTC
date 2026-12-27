"""Дослід 3: ширший стоп, лімітний вхід (мейкер), лише сесії й лише коли витрати малі відносно стопа."""
from r2 import *
# мейкер-вхід .02% + вихід: ціль лімітом .02%, стоп ринком .05%+прослизання
MK = dict(BTC=(.0004, .0008), ONDO=(.0004, .0011), HYPE=(.0004, .0010), PEPE=(.0004, .0011), XAU=(.0004, .0008), XAG=(.0004, .0009), NASDAQ=(.0004, .0009), EURUSD=(.00012, .00015))
def job3(a):
    n, tf, refn, slk, off = a; S = build(n, tf); ref = None
    if refn:
        q = build(refn, tf)[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
        ref = {f"r{k}": (q.c - sh(q.c, k)) / q.atr / k ** .5 for k in KS} | {"t4": q.t4, "dl4": pd.Series(q.dlt).rolling(4).mean().to_numpy(), "_i": q.idx}
    out = []
    for sg, s in S.items():
        N = len(s.c); F = feats(s, ref); i = np.arange(N)
        ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft))
        q = np.flatnonzero(ev & (i > 4000 // tf * 5) & (i < N - 8)); lowk = pd.Series(s.l).rolling(12).min().to_numpy()
        st = np.minimum(lowk[q] - .15 * s.atr[q], s.c[q] - slk * s.atr[q]); px = s.c[q] - off * s.atr[q]
        e = np.full(len(q), -1)                                   # заповнення: ціна пройшла НИЖЧЕ ліміту за 3 бари
        for k in (3, 2, 1): e = np.where(s.l[q + k] < px, q + k, e)
        ok = (e > 0) & (s.c[q] - st < 9 * s.atr[q]); q, st, px, e = q[ok], st[ok], np.minimum(px[ok], s.o[e[ok]]), e[ok]
        d = F.iloc[q].reset_index(drop=True); d["_t"], d["_n"], d["_s"], d["_q"] = s.idx[q], n, sg, q; d["_rk"] = (px - st) / np.abs(px)
        for tp in (.5, .7, 1.):
            R, G, X = simulate(s.o, s.h, s.l, s.c, e, px, st, np.full(len(q), tp), 24 * 60 // tf, 0.); d[f"_g{tp}"], d[f"_x{tp}"] = G, X - q
        out.append(d)
    return pd.concat(out)
def ds3(grp, tf, slk, off):
    p = f"/tmp/claude-0/s/599421155758/scratchpad/d3_{grp}_{tf}_{slk}_{off}.pkl"
    try: return pd.read_pickle(p)
    except OSError: pass
    L = CRYPTO if grp == "крипто" else FUND
    d = pd.concat([job3((n, tf, "BTC" if n in CRYPTO else None, slk, off)) for n in L]).sort_values("_t").reset_index(drop=True); d.to_pickle(p); return d
def net(d, tp, k=None):
    G = d[f"_g{tp}"].to_numpy(); a = np.array([MK[x] for x in d._n]); return G - np.where(G > 0, a[:, 0], a[:, 1]) / d._rk.to_numpy()
if __name__ == "__main__":
    grp, slk, off = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); d = ds3(grp, 15, slk, off); d = d[d._t < LOCK].reset_index(drop=True); o = []
    cr = d._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / d._rk.to_numpy()
    for tp in (.5, .7, 1.):
        p = wf(d, tp, step=4); G, R = d[f"_g{tp}"].to_numpy(), net(d, tp)
        for nm, m in (("усі", np.isfinite(p)), ("витрати<6%R", np.isfinite(p) & (cr < .06)), ("сесія", np.isfinite(p) & (cr < .1) & d.hour.between(7, 20).to_numpy() & (d.dow < 5).to_numpy())):
            if m.sum() < 500: continue
            for f in (1, .05, .01, .003):
                k = thin(d, np.where(m, p, -9), np.quantile(p[m], 1 - f), tp)
                o.append(f"{grp} стоп{slk} ліміт{off} TP{tp} {nm:12s} топ{100*f:5.1f}% n={len(k):5d} WR {(G[k]>0).mean()*100:5.1f} брудн {G[k].mean():+.3f} НЕТТО {R[k].mean():+.3f}")
    print("\n".join(o))
