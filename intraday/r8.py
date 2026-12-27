"""Дослід 8: частота проти вінрейту. Оцінки поза навчанням із r7.py, вхід за ринком (одразу / через 15 хв)."""
from r5 import *
S = "/tmp/claude-0/s/599421155758/scratchpad/"
def go(T, per, days):
    T = T.sort_values(["_t", "p"], ascending=[True, False], kind="stable").reset_index(drop=True)
    cr = T._n.map({k: v[1] for k, v in MK.items()}).to_numpy() / T._rk.to_numpy(); p = np.where(np.isfinite(T.p) & (cr < .06), T.p, -9)
    for thr in (.66, .68, .69, .70, .708, .716, .725, .741):
        o = f"{per} >={thr}:"
        for nm in ("mkt0", "mkt15"):
            k = thin(T, p, thr, nm); G = T[f"_g{nm}"].to_numpy()[k]; f = np.isfinite(G); k, G = k[f], G[f]; R = G - T._n.map(COST).to_numpy()[k] / T[f"_r{nm}"].to_numpy()[k]; q = p[k]; w = G > 0
            c = T._t.iloc[k].dt.normalize().value_counts()
            o += f" | {nm} {len(k)/days:.2f}/день, днів із сигналом {100*len(c)/days:.0f}%, WR {w.mean()*100:.1f} нетто {R.mean():+.3f}"
            if nm == "mkt0": o += " [" + " ".join(f"{a}-{b}: {w[(q>=a)&(q<b)].mean()*100:.0f}%/{((q>=a)&(q<b)).sum()}" for a, b in ((.66,.68),(.68,.70), (.70, .716), (.716, .741), (.741, 1)) if ((q >= a) & (q < b)).sum() > 5) + "]"
        print(o)
T, K = pd.read_pickle(S + "T7.pkl"), pd.read_pickle(S + "K7.pkl"); a = pd.Timestamp("2024-07-01")
go(T[(T._t >= a) & (T._t < LOCK)], "07.24-08.26", (LOCK - a).days); go(T[(T._t >= "2026-01-01") & (T._t < LOCK)], "01-08.26", 243); go(K[K._t >= LOCK], "09-12.26 OKX", 116)
