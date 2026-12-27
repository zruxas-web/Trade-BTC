"""Ознаки на обрізаній історії мають збігатися з ознаками на повній (інакше код бачить майбутнє)."""
from r3 import *
bad = 0
for n, T in (("BTC", "2025-03-12 13:30"), ("PEPE", "2025-10-10 21:15"), ("ONDO", "2026-02-05 07:00"), ("HYPE", "2026-05-20 16:45"), ("XAU", "2026-06-17 18:15"), ("EURUSD", "2025-08-01 12:45"), ("NASDAQ", "2026-07-15 14:00")):
    T = pd.Timestamp(T); d5 = load(n); full = d5[(d5.index >= T - pd.Timedelta(days=100)) & (d5.index < T + pd.Timedelta(days=10))]; b5 = load("BTC").reindex(full.index).ffill()
    def F(d, b):
        r = lambda x: x.resample("15min").agg(AGG).dropna(); S_ = build(n, 15, r(d)); q = build("BTC", 15, r(b))[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
        ref = {f"r{k}": (q.c - sh(q.c, k)) / q.atr / k ** .5 for k in KS} | {"t4": q.t4, "dl4": pd.Series(q.dlt).rolling(4).mean().to_numpy(), "_i": q.idx}
        return {sg: feats(s, ref).set_index(s.idx) for sg, s in S_.items()}
    A, B = F(full, b5), F(full[full.index < T], b5[b5.index < T])
    for sg in A:
        a = A[sg].loc[B[sg].index].iloc[-300:]; b = B[sg].iloc[-300:]; x = ~np.isclose(a, b, rtol=1e-3, atol=1e-3, equal_nan=True); bad += x.sum()
        if x.any(): print(n, sg, dict(zip(a.columns[x.any(0)], x.sum(0)[x.any(0)])))
print("розбіжностей:", bad)
