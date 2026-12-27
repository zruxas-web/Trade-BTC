"""Дослід 10: агент лише на перетинах RSI/жовтої лінії + фільтр якості. B: наявна модель, A: нова, навчена на самих перетинах (з ознаками RSI-лінії), AB: середнє.
Поріг обирається за даними до 2026, перевірка на 01-08.2026 і 09-12.2026. Вхід за ринком, витрати тейкера."""
from r7 import *
SP = "/tmp/claude-0/s/599421155758/scratchpad/"
def jobr(n):
    try: return pd.read_pickle(SP + f"rsi_{n}.pkl")
    except OSError: pass
    S = build(n, 15); q0 = build("BTC", 15)[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; P = pd.Series; out = []
    ref = {f"r{k}": (q0.c - sh(q0.c, k)) / q0.atr / k ** .5 for k in KS} | {"t4": q0.t4, "dl4": P(q0.dlt).rolling(4).mean().to_numpy(), "_i": q0.idx}
    for sg, s in S.items():
        N = len(s.c); i = np.arange(N); r = s.rsi; ma = P(r).rolling(14).mean().to_numpy(); m1 = sh(ma, 1); lo = P(r).rolling(20).min().to_numpy(); cr = (r > ma) & (sh(r, 1) <= m1) & (lo <= 30)
        last = P(np.where(cr, i, np.nan)).ffill().to_numpy(); turn = (ma > m1) & (m1 <= sh(ma, 2)) & (r > ma) & (i - last <= 10); ev = cr | turn
        F = feats(s, ref); E = {"r_ma": ma, "r_gap": r - ma, "r_sl": ma - m1, "r_sl3": ma - sh(ma, 3), "r_lo": lo, "r_mlo": P(ma).rolling(20).min().to_numpy(), "r_dn": P((r <= 30).astype(float)).rolling(20).sum().to_numpy(), "r_up": r - lo, "r_x": cr.astype(float), "r_bounce": (s.c - P(s.l).rolling(20).min().to_numpy()) / s.atr}
        for k, v in E.items(): F[k] = v.astype("float32")
        q = np.flatnonzero(ev & (i > 1300) & (i < N - 3)); st = np.minimum(P(s.l).rolling(12).min().to_numpy()[q] - .15 * s.atr[q], s.c[q] - 4 * s.atr[q]); ok = s.c[q] - st < 9 * s.atr[q]; q, st = q[ok], st[ok]
        d = F.iloc[q].reset_index(drop=True); d["_t"], d["_n"], d["_s"], d["_q"] = s.idx[q], n, sg, q; d["_r"] = (s.o[q + 1] - st) / np.abs(s.o[q + 1])
        for tp in (.5, 1.): _, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 96, 0.); d[f"_g{tp}"], d[f"_x{tp}"] = G, X - q
        out.append(d)
    d = pd.concat(out); d.to_pickle(SP + f"rsi_{n}.pkl"); return d
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(jobr, CRYPTO + XC)).sort_values("_t", kind="stable").reset_index(drop=True)
    base = pool(CRYPTO + XC); cb = [x for x in base if x[0] != "_" and x not in DROP]; yb = (base["_g0.5"] > 0).to_numpy(int); ca = [x for x in d if x[0] != "_" and x not in DROP]; XA = d[ca].to_numpy("float32"); a = pd.Timestamp("2024-07-01")
    tg = d._n.isin(CRYPTO).to_numpy()
    for k in ("A0.5", "A1.0", "B"): d[k] = np.nan
    for b in list(pd.date_range("2024-11-01", "2026-07-01", freq="4MS")) + [LOCK, pd.Timestamp("2026-12-28")]:
        te = ((d._t >= a) & (d._t < b)).to_numpy() & tg; tr = (d._t < a - pd.Timedelta(hours=26)).to_numpy(); d.loc[te, "B"] = prob(fit(base, cb, yb, a), d.loc[te, cb].to_numpy("float32"))
        for tp in ("0.5", "1.0"):
            y = (d[f"_g{tp}"] > 0).to_numpy(int); d.loc[te, "A" + tp] = np.mean([GB(max_iter=150, learning_rate=.03, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=20, max_features=.3, random_state=s).fit(XA[tr], y[tr]).predict_proba(XA[te])[:, 1] for s in range(4)], 0)
        a = b
    d["AB"] = (d["A0.5"] + d.B) / 2; e = d[d.B.notna()].reset_index(drop=True); e[[x for x in e if x[0] == "_"] + ["A0.5", "A1.0", "B", "AB"]].to_pickle(SP + "r10.pkl"); c = e._n.map(COST).to_numpy() / e._r.to_numpy()
    per = np.where(e._t < "2026-01-01", 0, np.where(e._t < LOCK, 1, 2)); dy = (549, 243, 117)
    for key, tp in (("B", .5), ("A0.5", .5), ("AB", .5), ("A1.0", 1.)):
        for f in (1, .3, .15, .07, .03):
            thr = np.quantile(e[key][per == 0], 1 - f); o = f"{key:4s} ціль {tp}R топ{100*f:3.0f}% >={thr:.3f}"
            for j in range(3):
                k = thin(e, np.where((per == j) & (c < .13), e[key], -9), thr, tp)
                if len(k) > 4: G = e[f"_g{tp}"].to_numpy()[k]; o += f" | {('07.24-12.25','01-08.26','09-12.26')[j]} n={len(k):4d} ({len(k)/dy[j]:.1f}/день) {100*(G>0).mean():.0f}% нетто {(G-c[k]).mean():+.3f}"
            print(o)
