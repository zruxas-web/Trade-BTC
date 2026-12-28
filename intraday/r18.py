"""Дослід 18: робочий код h1.py, модель навчена до 01.09.2026, перевірка 09-12.2026 на OKX. Пороги з Binance 07.24-12.25 (r17)."""
from h1 import *
from r17 import path, wk
from r17b import show
if __name__ == "__main__":
    e = pd.read_pickle(SP + "e17.pkl"); e["p_сер"] = (e["p_без нових"] + e["p_+TA+ширина"]) / 2; th = {r: show(e, "p_сер", CRYPTO, r, "Binance", (.5,))[2] for r in (2, 1.5, 1)}; print(th)
    D = {n: candles(n, 270 if n in CRYPTO else 150) for n in AL}; br = breadth_of(D); K = pd.concat([cand(n, D, br) for n in CRYPTO]).sort_values("_t", kind="stable").reset_index(drop=True); K = K[(K._t >= LOCK) & (K._t < "2026-12-26")].reset_index(drop=True); K["p"] = predict(joblib.load(SP + "h1_lock.pkl"), K)
    B = e[(e._t >= LOCK) & e._n.isin(CRYPTO)]; z = B.merge(K, on=["_t", "_n", "_s"]); print("Binance/OKX пар", len(z), len(B), len(K), "кор %.3f" % z["p_сер"].corr(z.p), "мед. різниця %.4f" % (z["p_сер"] - z.p).abs().median())
    K.to_pickle(SP + "K18.pkl"); import r17; r17.load = lambda n, tf: D[n]; K = pd.concat([path((n, K[K._n == n].copy())) for n in CRYPTO]).sort_values(["_t", "p"], ascending=[True, False], kind="stable").reset_index(drop=True)
    for r, t in th.items():
        for ex in ("0_0.5", "1_0.5", "2_0.5", "0_1.0", "1_1.0"):
            G = K["_g" + ex].to_numpy(); k = thin(K, np.where(K._cs < .12, K.p, -9), t, ex); k = k[np.isfinite(G[k])]; n_ = G[k] - (K._n.map(COST).to_numpy() / K["_r" + ex].to_numpy())[k]; m, s = wk(K._t.iloc[k], n_)
            print(f"OKX 09-12.26 поріг {t:.3f} (~{r}/д) вхід_ціль {ex}: {len(k)/115:.1f}/день n={len(k)} WR {(G[k]>0).mean()*100:.0f}% нетто {m:+.3f}±{s:.3f}", K._n.iloc[k].value_counts().to_dict() if ex == "0_0.5" else "")
