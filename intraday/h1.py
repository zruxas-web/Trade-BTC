"""Робоча 1h-модель: кандидати й ознаки з 15m свічок (Binance чи OKX), без похідних даних і без майбутнього. Навчання: python3 intraday/h1.py --train"""
from r14 import *
from okx import candles
import joblib
from concurrent.futures import ThreadPoolExecutor
KEEP = ("m1", "m4", "m16", "m96"); MODEL = Path(__file__).with_name("model_h1.pkl")
for x in XC: COST[x] = .0012
def breadth_of(D):
    C = pd.DataFrame({n: np.log(D[n].close) for n in AL}); v = C.diff().rolling(480, min_periods=200).std().mean(axis=1) * 4; o = pd.DataFrame({f"m{k}": C.diff(k).mean(axis=1) / v / (k / 16) ** .5 for k in (1, 4, 16, 96)}); o["up"] = (C > C.rolling(96).mean()).where(C.notna()).mean(axis=1); o["disp"] = C.diff(16).std(axis=1) / v; return o
def cand(n, D, br, last=None):
    """D: 15m дані; беруться лише повні години. last: скільки останніх годин."""
    hr = lambda x: x.resample("60min").agg({**AGG, "_c": "count"}).query("_c == 4").drop(columns="_c") if "_c" in x else hr(x.assign(_c=1.))
    d = hr(D[n]); q0 = build("BTC", 60, hr(D["BTC"]))[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; b = br.reindex(d.index + pd.Timedelta(minutes=45)); out = []
    ref = {f"r{k}": (q0.c - sh(q0.c, k)) / q0.atr / k ** .5 for k in KS} | {"t4": q0.t4, "dl4": np.zeros(len(q0.c)), "_i": q0.idx}
    for sg, s in build(n, 60, d).items():
        F = feats(s, ref); X = {"w_" + k: sg * b[k].to_numpy() for k in KEEP} | {"w_up": sg * (b.up.to_numpy() - .5), "w_disp": b.disp.to_numpy()} | ta(s, d.volume.to_numpy())
        for k, v in X.items(): F[k] = np.asarray(v, "float32")
        N = len(s.c); i = np.arange(N); g = F.x_rgap.to_numpy(); rx = (g > 0) & (sh(g, 1) <= 0)
        ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft)) | rx
        q = np.flatnonzero(ev & (i > 600) & (i >= (N - last if last else 0))); st = np.minimum(pd.Series(s.l).rolling(12).min().to_numpy()[q] - .15 * s.atr[q], s.c[q] - 2.5 * s.atr[q]); ok = s.c[q] - st < 8 * s.atr[q]; q, st = q[ok], st[ok]
        if not len(q): continue
        z = F.iloc[q].reset_index(drop=True); z["_t"], z["_n"], z["_s"], z["_st"] = s.idx[q], n, sg, st; z["_q"] = q; z["_cs"] = COST[n] * np.abs(s.c[q]) / (s.c[q] - st)
        yr = (pd.Series((rx & (F.x_rlo.to_numpy() <= 30)).astype(float)).rolling(4).max().to_numpy() > 0) & (g > 0); fl = (("RSI перетнув жовту лінію після " + ("перепроданості" if sg == 1 else "перекупленості"), yr), ("зняття ліквідності", s.age < 12), ("дивергенція RSI", s.div > 3), ("свічковий патерн", s.pat > 0), ("злам структури (CHoCH)", s.choch < 12), ("ціна у зоні FVG", (s.fage < 40) & (s.l <= s.ft)), ("за трендом D1", s.tD > 0), ("ринок іде туди ж", X["w_m96"] > .3))
        z["_why"] = [", ".join(w for w, m in fl if m[j]) for j in q]; out.append(z)
    return pd.concat(out) if out else None
def cols(d): c = [x for x in d if x[0] != "_" and x not in DROP and x[:2] != "y_" and x != "w_rel"]; return [[x for x in c if x[:2] not in ("x_", "w_")], c]
def fit_h1(d, upto):
    tr0 = np.flatnonzero((d._t < upto - pd.Timedelta(hours=80)).to_numpy()); M = []
    for cc in cols(d):
        X = d[cc].to_numpy("float32"); G = []
        for tg in ("_ga", "_gb"):
            y = (d[tg] > 0).to_numpy(int)
            for s in range(2):
                q = np.random.default_rng(s).choice(tr0, min(350_000, len(tr0)), replace=False); G.append(GB(max_iter=200, learning_rate=.04, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=20, max_features=.3, random_state=s).fit(X[q], y[q]))
        M.append((cc, G))
    return M
def predict(M, d): return np.mean([np.mean([m.predict_proba(d[cc].to_numpy("float32"))[:, 1] for m in G], 0) for cc, G in M], 0)
if __name__ == "__main__":
    import sklearn; from r16 import job16
    with ProcessPoolExecutor(3) as ex: d = pd.concat(ex.map(job16, AL)).sort_values("_t", kind="stable").reset_index(drop=True)
    if "--train" in sys.argv: joblib.dump({"M": fit_h1(d, pd.Timestamp("2026-12-30")), "sklearn": sklearn.__version__, "upto": "2026-12-26"}, MODEL, compress=3); print("збережено", MODEL.stat().st_size)
    else: joblib.dump(fit_h1(d, LOCK), SP + "h1_lock.pkl"); d[d._t >= "2026-08-15"].to_pickle(SP + "d16tail.pkl")
