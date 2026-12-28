"""Дослід 14: які нові індикатори справді додають якості? До моделі по черзі додаються групи ознак, порівняння при однаковій частоті сигналів.
TA: RSI-лінія, RSI2, StochRSI, MACD, Bollinger, ADX, Supertrend, MFI, профіль обсягу (POC), VWAP тижня. ШИР: ширина ринку 16 монет. ДЕР: OI, лонг/шорт, фандинг, премія."""
from r7 import *
SP = "/tmp/claude-0/s/599421155758/scratchpad/"; AL = CRYPTO + XC
def adx(h, l, c, n=14):
    up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0]); pc = np.r_[c[0], c[:-1]]; tr = ewm(np.maximum(h, pc) - np.minimum(l, pc), 1 / n) + 1e-12
    p, m = 100 * ewm(np.where((up > dn) & (up > 0), up, 0), 1 / n) / tr, 100 * ewm(np.where((dn > up) & (dn > 0), dn, 0), 1 / n) / tr; return ewm(100 * np.abs(p - m) / (p + m + 1e-12), 1 / n), p - m
@njit(cache=True)
def supertrend(h, l, c, a, k):
    n = len(c); d = np.ones(n); u = l_ = 0.; dist = np.zeros(n); fu, fl = h[0], l[0]
    for i in range(1, n):
        m = (h[i] + l[i]) / 2; u, l_ = m + k * a[i], m - k * a[i]
        fu = u if (u < fu or c[i - 1] > fu) else fu; fl = l_ if (l_ > fl or c[i - 1] < fl) else fl
        d[i] = (1. if c[i] > fu else -1.) if d[i - 1] < 0 else (-1. if c[i] < fl else 1.); dist[i] = (c[i] - (fl if d[i] > 0 else fu)) / a[i]
    return d, dist
@njit(cache=True)
def poc(c, v, a, w=192, b=40):
    n = len(c); o = np.full(n, np.nan)
    for i in range(w, n):
        lo = hi = c[i]
        for k in range(i - w + 1, i + 1): lo = min(lo, c[k]); hi = max(hi, c[k])
        s = (hi - lo) / b + 1e-12; z = np.zeros(b + 1)
        for k in range(i - w + 1, i + 1): z[int((c[k] - lo) / s)] += v[k]
        o[i] = (c[i] - (lo + (np.argmax(z) + .5) * s)) / a[i]
    return o
def ta(s, v):
    P = pd.Series; c, a, r = s.c, s.atr, s.rsi; ma = P(r).rolling(14).mean().to_numpy(); sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; df = np.diff(c, prepend=c[0]); u, w = ewm(np.clip(df, 0, None), .5), ewm(np.clip(-df, 0, None), .5)
    lo, hi = P(r).rolling(14).min(), P(r).rolling(14).max(); st = ((P(r) - lo) / (hi - lo + 1e-9)).rolling(3).mean(); mc = ewm(c, 2 / 13) - ewm(c, 2 / 27); m20, s20 = P(c).rolling(20).mean(), P(c).rolling(20).std(); bw = 4 * s20 / a; tp = (s.h + s.l + c) / 3; fl = np.sign(np.diff(tp, prepend=tp[0])) * np.abs(tp) * v
    ax, di = adx(s.h, s.l, c); sd, dist = supertrend(s.h, s.l, c, a, 3.); wk = P(s.idx).dt.to_period("W").to_numpy(); vv = P(v + 1e-9); vw = (P(c * (v + 1e-9)).groupby(wk).cumsum() / vv.groupby(wk).cumsum()).to_numpy()
    return {"x_rma": ma, "x_rgap": r - ma, "x_rsl": ma - sh(ma, 3), "x_rlo": P(r).rolling(20).min(), "x_rhi": P(r).rolling(20).max(), "x_rsi2": 100 * u / (u + w + 1e-12), "x_srsi": st, "x_macd": (mc - ewm(mc, .2)) / a, "x_macds": mc / a, "x_bb": (P(c) - m20) / (s20 + 1e-12), "x_bw": bw, "x_bwp": bw / bw.rolling(480).mean(),
            "x_adx": ax, "x_di": di, "x_st": sd, "x_std": dist, "x_mfi": P(np.clip(fl, 0, None)).rolling(14).sum() / (P(np.abs(fl)).rolling(14).sum() + 1e-9), "x_poc": poc(c, v, a), "x_vwapw": (c - vw) / a}
def extra(n):
    d = load(n, 15); out = []; S = build(n, 15, d); br = pd.read_pickle(SP + "breadth.pkl").reindex(d.index); q = DIR / "deriv" / f"{n}.pkl"; z = None
    if q.exists():
        o = pd.read_pickle(q); o = o[~o.index.duplicated()].reindex(d.index + pd.Timedelta(minutes=15)); L = np.log(o.sum_open_interest_value.where(o.sum_open_interest_value > 0)); LQ = np.log(o.sum_open_interest.where(o.sum_open_interest > 0)); g = lambda x, k: (x / x.rolling(k, min_periods=k // 2).mean() - 1)
        z = {"y_oi1": LQ.diff(4), "y_oi4": LQ.diff(16), "y_oi24": LQ.diff(96), "y_oiz": (LQ - LQ.rolling(672, min_periods=300).mean()) / LQ.rolling(672, min_periods=300).std()}
        zs = {"y_ls": np.log(o.count_long_short_ratio.clip(lower=.01)), "y_top": np.log(o.sum_toptrader_long_short_ratio.clip(lower=.01)), "y_tk": np.log(o.sum_taker_long_short_vol_ratio.clip(lower=.01)).rolling(4).mean(), "y_prem": o.prem.rolling(4).mean() * 1e4, "y_fund": o.fund * 1e4}
        for k in ("y_ls", "y_top", "y_prem"): zs[k + "d"] = zs[k] - zs[k].rolling(96, min_periods=40).mean()
    for sg, s in S.items():
        f = ta(s, d.volume.to_numpy()); f |= {"w_" + k: sg * br[k].to_numpy() for k in ("m1", "m4", "m16", "m96")} | {"w_up": sg * (br.up.to_numpy() - .5), "w_disp": br.disp.to_numpy(), "w_rel": s.c * 0 + sg * (np.log(d.close).diff(16).to_numpy() / br.vol.to_numpy()) - sg * br.m16.to_numpy()}
        if z is not None:
            f |= {k: x.to_numpy() for k, x in z.items()} | {k: sg * x.to_numpy() for k, x in zs.items()}; dr = np.log(np.abs(s.c)); f["y_oixr"] = sg * np.r_[np.full(16, np.nan), dr[16:] - dr[:-16]] * sg * 100 * np.sign(z["y_oi4"].to_numpy())
        out.append(pd.DataFrame({k: np.asarray(v, "float32") for k, v in f.items()}).assign(_t=d.index, _n=n, _s=sg))
    return pd.concat(out)
def breadth():
    C = pd.DataFrame({n: np.log(load(n, 15).close) for n in AL}); v = C.diff().rolling(480, min_periods=200).std().mean(axis=1) * 4; o = pd.DataFrame({f"m{k}": C.diff(k).mean(axis=1) / v / (k / 16) ** .5 for k in (1, 4, 16, 96)}); o["up"] = (C > C.rolling(96).mean()).where(C.notna()).mean(axis=1); o["disp"] = C.diff(16).std(axis=1) / v; o["vol"] = v; o.to_pickle(SP + "breadth.pkl")
def join(d, E): return d.merge(E, on=["_t", "_n", "_s"], how="left")
if __name__ == "__main__":
    breadth()
    with ProcessPoolExecutor(3) as ex: E = pd.concat(ex.map(extra, AL))
    base = join(pool(AL), E); T = join(pd.read_pickle(SP + "T7.pkl"), E[E._n.isin(CRYPTO)]); full = pd.concat(map(job5, CRYPTO)); T = T.merge(full[[x for x in full if x[0] != "_"] + ["_t", "_n", "_s"]], on=["_t", "_n", "_s"]); base.to_pickle(SP + "b14.pkl"); T.to_pickle(SP + "T14.pkl"); print(len(base), len(T), [x for x in base if x[:2] in ("x_", "w_", "y_")].__len__())
