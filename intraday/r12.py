"""Дослід 12: RSI + жовта лінія на 1h і 4h (свінг). Вхід наступним баром, стоп за екстремум 20 барів, утримання до 7 днів (1h) / 20 днів (4h), комісії + фандинг лонга 0.03%/день."""
from r9 import *
ROOT = DIR.parent
def long_hist(p):
    d = pd.read_csv(p); d.index = pd.to_datetime(d.iloc[:, 0]); d = d.rename(columns=str.lower); d["tb"] = d.get("taker_base", d.get("tb", 0.)); return d[["open", "high", "low", "close", "volume", "tb"]].astype(float)
LONG = {"BTC(2019+)": "klines_1h.csv.gz", "PAXG(золото)": "paxg/klines_1h.csv.gz"}
for k in LONG: C[k] = .0011
def job12(a):
    n, tf = a; d = long_hist(ROOT / LONG[n]).resample(f"{tf}min").agg(AGG).dropna() if n in LONG else None; out = []; mb = 168 if tf == 60 else 120
    for sg, s in build(n, tf, d).items():
        N = len(s.c); i = np.arange(N); P = pd.Series; r = s.rsi; ma = P(r).rolling(14).mean().to_numpy(); sh = lambda x, k=1: np.r_[np.full(k, np.nan), x[:-k]]; r1, m1 = sh(r), sh(ma)
        lo = P(r).rolling(20).min().to_numpy(); cr = (r > ma) & (r1 <= m1) & (lo <= 30); last = P(np.where(cr, i, np.nan)).ffill().to_numpy(); turn = (ma > m1) & (m1 <= sh(ma, 2)) & (i - last <= 10) & (r > ma); ex = P(s.l).rolling(20).min().to_numpy()
        e200 = ewm(s.c, 2 / 201); dv = P(s.div).rolling(10).max().to_numpy() > 3
        Z = {"випадковий вхід": i % 7 == 0, "випадковий за трендом D1": (i % 5 == 0) & (s.tD > 0), "1 зона30 + перетин": cr, "2 + лінія нижче 40": cr & (ma < 40), "3 лінія теж розвернулась": turn, "4 зона25": cr & (lo <= 25), "5 зона20": cr & (lo <= 20),
             "6 =1 за трендом D1": cr & (s.tD > 0), "7 =1 проти тренду D1": cr & (s.tD < 0), "8 =3 за трендом D1": turn & (s.tD > 0), "9 =1 за EMA200": cr & (s.c > e200), "10 =1 + дивергенція": cr & dv, "11 =1 + патерн": cr & (s.pat > 0)}
        for nm, m in Z.items():
            q = np.flatnonzero(m & (i > 220) & (i < N - 3)); st = np.minimum(ex[q] - .15 * s.atr[q], s.c[q] - s.atr[q])
            for tp in (.5, 1., 2., 3., 0.):
                if tp: _, G, X = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), mb, 0.)
                else: G, X = rsi_exit(s.o, s.h, s.l, s.c, r, ma, q + 1, st, mb)
                k, b = [], -1
                for j in range(len(q)):
                    if q[j] >= b and G[j] == G[j]: k.append(j); b = X[j]
                k = np.array(k, int)
                if len(k): e = np.abs(s.o[q[k] + 1]); rk = np.abs(s.o[q[k] + 1] - st[k]); hold = (X[k] - q[k]) * tf / 1440; out.append(pd.DataFrame({"n": n, "tf": tf, "sg": sg, "z": nm, "tp": tp, "t": s.idx[q[k]], "g": G[k], "net": G[k] - (C[n] + .0003 * hold * (sg == 1)) * e / rk}))
    return pd.concat(out)
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: d = pd.concat(ex.map(job12, [(n, tf) for n in CRYPTO + FUND + ALT + list(LONG) for tf in (60, 240)]))
    d["grp"] = d.n.map({**{k: "4 монети" for k in CRYPTO}, **{k: "8 інших монет" for k in ALT}, **{k: "фонд" for k in FUND}}).fillna(d.n); d.to_pickle("/tmp/claude-0/s/599421155758/scratchpad/r12.pkl")
    f = lambda x: f"{(x.g>0).mean()*100:3.0f}%/{x.net.mean():+.2f}"; pd.set_option("display.width", 250, "display.max_columns", 30)
    for g in ("4 монети", "8 інших монет", "BTC(2019+)", "PAXG(золото)", "фонд"):
        for tf in (60, 240):
            x = d[(d.grp == g) & (d.tf == tf)]; y = x.groupby(["z", "tp"], sort=False)[["g", "net"]].apply(f).unstack(); y.columns = ["0.5R", "1R", "2R", "3R", "вихід RSI"]; y["n(1R)"] = x[x.tp == 1].groupby("z").size()
            for sg, l in ((1, "лонг 2R"), (-1, "шорт 2R")): y[l] = x[(x.tp == 2) & (x.sg == sg)].groupby("z")[["g", "net"]].apply(f)
            print(f"\n{g} {tf//60}h\n", y.to_string())
