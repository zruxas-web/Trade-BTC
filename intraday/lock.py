"""Відкладений тест крипто-моделі: навчання до 01.09.2026, перевірка на 09-12.2026. Правила зафіксовані заздалегідь."""
from r4 import *
THR, THR_A, MAXC = .716, .741, .06
if __name__ == "__main__":
    d = pool(CRYPTO + XC); p = wf4(d, CRYPTO, .5, LOCK, step=4, end=pd.Timestamp("2026-12-28"))
    G, R = d["_g0.5"].to_numpy(), net(d, .5); cr = d._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / d._rk.to_numpy(); m = np.isfinite(p) & (cr < MAXC); base = thin(d, np.where(m, p, -9), -1, .5)
    print("усі кандидати: n", len(base), "WR %.1f НЕТТО %+.3f" % ((G[base] > 0).mean() * 100, R[base].mean()))
    for t in (.70, THR, .731, THR_A):
        k = thin(d, np.where(m, p, -9), t, .5); q = d.iloc[k]; w = G[k] > 0; n = len(k)
        if n: print(f"p>={t}: n={n} WR {w.mean()*100:.1f}% (±{196*np.sqrt(w.mean()*(1-w.mean())/n):.0f}) НЕТТО {R[k].mean():+.3f}R сума {R[k].sum():+.1f}R", dict(pd.Series(w).groupby(q._n.to_numpy()).agg(lambda x: f"{x.sum()}/{len(x)}")), dict(pd.Series(w).groupby(q._t.dt.strftime("%m").to_numpy()).agg(lambda x: f"{x.sum()}/{len(x)}")))
