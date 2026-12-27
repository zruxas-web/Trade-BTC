"""Дослід 6: фонд, у навчання додано PAXG (довга історія золота); витрати біржі та брокера. LOCK не чіпаємо."""
from r4 import *
if __name__ == "__main__":
    L = FUND + XF + ["PAXG"]; MK["PAXG"] = (.0004, .001); d = pool(L); d = d[d._t < LOCK].reset_index(drop=True)
    B = d._n.map({**COST, **BROKER}).to_numpy() / d._rk.to_numpy()
    for tp in (.5, 1.):
        p = wf4(d, FUND, tp, pd.Timestamp("2026-03-01"), step=2); G, R = d[f"_g{tp}"].to_numpy(), net(d, tp)
        for nm, m in (("усі", np.isfinite(p)), ("брокер витрати<6%R", np.isfinite(p) & (B < .06)), ("те саме, будні 7-20", np.isfinite(p) & (B < .06) & d.hour.between(7, 20).to_numpy() & (d.dow < 5).to_numpy())):
            for f in (1, .05, .02, .01, .005):
                k = thin(d, np.where(m, p, -9), np.quantile(p[m], 1 - f), tp); I = pd.Series(G[k] > 0).groupby(d._n.to_numpy()[k]).agg(["size", "mean"])
                print(f"TP{tp} {nm} топ{100*f}% n={len(k)} WR {(G[k]>0).mean()*100:.1f} брудн {G[k].mean():+.3f} БІРЖА {R[k].mean():+.3f} БРОКЕР {(G[k]-B[k]).mean():+.3f} |", " ".join(f"{a}:{int(b['size'])}/{b['mean']*100:.0f}%" for a, b in I.iterrows()))
