"""Дослід 16: модель з усіма індикаторами на 1h (тримання до 3 днів). Стоп 2.5 ATR або за екстремум 12 барів, цілі 0.5R і 1R, вхід за ринком."""
from r14 import *
from r15 import evaluate, roc_auc_score, wfit
def job16(n):
    d = load(n, 60); S = build(n, 60, d); q0 = build("BTC", 60)[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; br = pd.read_pickle(SP + "breadth.pkl").reindex(d.index + pd.Timedelta(minutes=45)); out = []
    ref = {f"r{k}": (q0.c - sh(q0.c, k)) / q0.atr / k ** .5 for k in KS} | {"t4": q0.t4, "dl4": pd.Series(q0.dlt).rolling(4).mean().to_numpy(), "_i": q0.idx}
    o = pd.read_pickle(DIR / "deriv" / f"{n}.pkl"); o = o[~o.index.duplicated()].reindex(d.index + pd.Timedelta(hours=1)); LQ = np.log(o.sum_open_interest.where(o.sum_open_interest > 0)); ls = np.log(o.count_long_short_ratio.clip(lower=.01)); tp_ = np.log(o.sum_toptrader_long_short_ratio.clip(lower=.01)); dm = lambda x: x - x.rolling(168, min_periods=48).mean()
    for sg, s in S.items():
        F = feats(s, ref); X = {"y_oi4": LQ.diff(4), "y_oi24": LQ.diff(24), "y_oiz": dm(LQ), "y_ls": sg * ls, "y_lsd": sg * dm(ls), "y_topd": sg * dm(tp_), "y_prem": sg * o.prem * 1e4, "y_premd": sg * dm(o.prem) * 1e4, "y_fund": sg * o.fund * 1e4} | {"w_" + k: sg * br[k] for k in ("m1", "m4", "m16", "m96")} | {"w_up": sg * (br.up - .5), "w_disp": br.disp}
        X = {k: v.to_numpy() for k, v in X.items()} | ta(s, d.volume.to_numpy())
        for k, v in X.items(): F[k] = np.asarray(v, "float32")
        N = len(s.c); i = np.arange(N); ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft)) | ((F.x_rgap > 0) & (sh(F.x_rgap.to_numpy(), 1) <= 0)).to_numpy()
        q = np.flatnonzero(ev & (i > 600) & (i < N - 3)); st = np.minimum(pd.Series(s.l).rolling(12).min().to_numpy()[q] - .15 * s.atr[q], s.c[q] - 2.5 * s.atr[q]); ok = s.c[q] - st < 8 * s.atr[q]; q, st = q[ok], st[ok]
        z = F.iloc[q].reset_index(drop=True); z["_t"], z["_n"], z["_s"], z["_q"] = s.idx[q], n, sg, q; z["_rk"] = z["_ra"] = z["_rb"] = (s.o[q + 1] - st) / np.abs(s.o[q + 1])
        for nm, tp in (("a", .5), ("b", 1.)): _, G, Y = simulate(s.o, s.h, s.l, s.c, q + 1, np.full(len(q), np.nan), st, np.full(len(q), tp), 72, 0.); z["_g" + nm], z["_x" + nm] = G, Y - q
        out.append(z)
    return pd.concat(out)
if __name__ == "__main__":
    from r15 import wfit
    with ProcessPoolExecutor(3) as ex: d = pd.concat(ex.map(job16, AL)).sort_values("_t", kind="stable").reset_index(drop=True)
    T = d[d._n.isin(CRYPTO)].reset_index(drop=True); O = d[d._n.isin(XC)].reset_index(drop=True); c = [x for x in d if x[0] != "_"]; print(len(d), len(T), len(c), "медіана стопа %.2f%%" % (100 * T._rk.median()), flush=True)
    for x in XC: COST[x] = .0012
    for nm, tp in (("a", "0.5R"), ("b", "1R")):
        cb = [x for x in c if x[:2] not in ("x_", "w_", "y_")]
        for l, cc in (("старі ознаки", cb), ("усі індикатори", c)):
            p = wfit(d, pd.concat([T, O], ignore_index=True), cc, tgt="_g" + nm, seeds=2); pt, po = p[:len(T)], p[len(T):]; evaluate(T, pt, f"1h {tp} {l} 4мон", (2., 1., .3), nm); evaluate(O, po, f"1h {tp} {l} 12 ін", (6., 3., 1.), nm)
            pd.to_pickle((T[[x for x in T if x[0] == "_"]].assign(p=pt), O[[x for x in O if x[0] == "_"]].assign(p=po)), SP + f"P16_{nm}_{len(cc)}.pkl")
