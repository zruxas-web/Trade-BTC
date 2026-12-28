"""Дослід 17: суворий іспит 1h-моделі. Лише ознаки, доступні наживо з OKX; угода рахується по 15m свічках; вхід одразу / через 15 / 30 хв; цілі 0.5-2R; довірчий інтервал за тижнями."""
from r16 import *
OUTS = [(dl, tp) for dl in (0, 1, 2) for tp in (.5, .75, 1., 1.5, 2.)]
def path(a):
    n, d = a; m = load(n, 15); d = d.sort_values("_t", kind="stable").copy(); e0 = m.index.searchsorted(d._t + pd.Timedelta(hours=1))
    for sg in (1, -1):
        k = np.flatnonzero((d._s == sg).to_numpy()); o, c = sg * m.open.to_numpy(), sg * m.close.to_numpy(); h, l = (m.high.to_numpy(), m.low.to_numpy()) if sg == 1 else (-m.low.to_numpy(), -m.high.to_numpy()); st = d["_st"].to_numpy()[k]
        for dl, tp in OUTS:
            e = np.minimum(e0[k] + dl, len(o) - 1); _, G, X = simulate(o, h, l, c, e, np.full(len(k), np.nan), st, np.full(len(k), tp), 288, 0.); nm = f"{dl}_{tp}"
            for col, v in (("_g" + nm, G), ("_x" + nm, (X - e0[k]) // 4 + 1), ("_r" + nm, (o[e] - st) / np.abs(o[e]))):
                if col not in d: d[col] = np.nan
                d.iloc[k, d.columns.get_loc(col)] = v
    return d
def wk(t, r): w = pd.Series(r).groupby(pd.DatetimeIndex(t).to_period("W").astype(str).to_numpy()).agg(["sum", "size"]); m = w["sum"].sum() / w["size"].sum(); return m, 1.96 * np.sqrt(((w["sum"] - m * w["size"]) ** 2).sum()) / w["size"].sum()
if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex: d = pd.concat(ex.map(job16, AL)).sort_values("_t", kind="stable").reset_index(drop=True)
    o = pd.concat([pd.Series(load(n, 60).open.shift(-1).to_numpy(), index=pd.MultiIndex.from_product([[n], load(n, 60).index])) for n in AL]); op = o.reindex(pd.MultiIndex.from_arrays([d._n, d._t])).to_numpy(); d["_st"] = d._s * op - d._rk * op      # стоп у дзеркальних цінах
    c = [x for x in d if x[0] != "_" and x not in DROP and x[:2] not in ("y_",)]; c0 = [x for x in c if x[:2] not in ("x_", "w_")]; d["_big"] = (d._gb > 0).astype(float)
    for l, cc in (("без нових", c0), ("+TA+ширина", c)): d["p_" + l] = (wfit(d, d, cc, tgt="_ga", seeds=2) + wfit(d, d, cc, tgt="_gb", seeds=2)) / 2; print(l, len(cc), flush=True)
    e = d[d["p_без нових"].notna()]; e = e[[x for x in e if x[0] == "_"] + [x for x in e if x[:2] == "p_"]]
    with ProcessPoolExecutor(3) as ex: e = pd.concat(ex.map(path, [(n, e[e._n == n]) for n in AL])).sort_values("_t", kind="stable").reset_index(drop=True)
    e.to_pickle(SP + "e17.pkl")
