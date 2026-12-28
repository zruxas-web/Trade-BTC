from r17 import *
for x in XC: COST[x] = .0012
def show(e, key, L, rate, nm, tps=(.5, .75, 1., 1.5, 2.), dls=(0,)):
    T = e[e._n.isin(L)].sort_values(["_t", key], ascending=[True, False], kind="stable").reset_index(drop=True); per = np.where(T._t < "2026-01-01", 0, np.where(T._t < LOCK, 1, 2)); D = (549, 243, 117); p = T[key].to_numpy()
    for dl in dls:
        for tp in tps:
            ex = f"{dl}_{tp}"; cs = T._n.map(COST).to_numpy() / T["_r" + ex].to_numpy(); G = T["_g" + ex].to_numpy(); ok = cs < .12; lo, hi = np.quantile(p[per == 0], [.3, .9999])
            for _ in range(12): th = (lo + hi) / 2; lo, hi = (th, hi) if len(thin(T, np.where(ok & (per == 0), p, -9), th, ex)) / 549 > rate else (lo, th)
            o = f"{nm} {rate}/д вхід+{15*dl}хв ціль {tp}R:"; al = []
            for j in range(3):
                k = thin(T, np.where(ok & (per == j), p, -9), th, ex); k = k[np.isfinite(G[k])]; al += list(k); o += f" {len(k)/D[j]:.1f}/д {(G[k]>0).mean()*100:.0f}% {(G[k]-cs[k]).mean():+.3f};"
            k = np.array(al); m, s = wk(T._t.iloc[k], G[k] - cs[k]); r = np.flatnonzero(ok & (np.arange(len(T)) % 9 == 0)); r = r[np.isfinite(G[r])]; o += f" РАЗОМ n={len(k)} {(G[k]>0).mean()*100:.0f}% {m:+.3f}±{s:.3f} шортів {100*(T._s.iloc[k]==-1).mean():.0f}% | випадк {(G[r]>0).mean()*100:.0f}% {(G[r]-cs[r]).mean():+.3f}"; print(o)
    return T, k, th
if __name__ == "__main__":
    e = pd.read_pickle(SP + "e17.pkl"); e["p_сер"] = (e["p_без нових"] + e["p_+TA+ширина"]) / 2
    for key in ("p_без нових", "p_+TA+ширина", "p_сер"):
        for L, nm, rates in ((CRYPTO, "4мон", (2, 1)), (XC, "12ін", (6, 3))):
            for r in rates: show(e, key, L, r, f"{key[2:]} {nm}")
    print("\nзапізнення"); show(e, "p_сер", CRYPTO, 1, "сер 4мон", (.5, 1.), (0, 1, 2)); show(e, "p_сер", XC, 3, "сер 12ін", (.5, 1.), (1, 2))
    print("\nсторони, 1R"); 
    for sg, s in ((1, "лонг"), (-1, "шорт")):
        show(e[e._s == sg], "p_сер", CRYPTO, .5, s + " 4мон", (.5, 1.)); show(e[e._s == sg], "p_сер", XC, 1.5, s + " 12ін", (.5, 1.))
