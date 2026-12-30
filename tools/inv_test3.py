#!/usr/bin/env python3
"""Сторінка 6629: ТВХ на пробитті наклонки. Вхід за лінією або після закриття; стоп за край робочого ТФ або за проторговку молодшого ТФ; ліміт на поверненні до лінії.
Виконання по 5m, спірна свічка = стоп, витрати як в inv_test2. Результат: docs/inv_test3.csv"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr
from tekhnika import syhnaly
from tekhnika_test import AGG
from inv_test2 import ugoda, stat, TF
LOW = {"1h": "15min", "4h": "1h", "1D": "4h"}


def run(job):
    sym, tf = job; b = pd.read_pickle(DATA / "arh" / f"{sym}.pkl"); d = b.resample(tf).agg(AGG).dropna(); m = b.resample(LOW[tf]).agg(AGG).dropna()
    if len(d) < 400: return []
    o, h, l, c = (d[x].to_numpy() for x in AGG); a = atr(h, l, c); mo, mh, ml, mc = (m[x].to_numpy() for x in AGG); ma = atr(mh, ml, mc); D = b.resample("1D").agg(AGG).dropna(); tr50 = np.sign(D.close - D.close.ewm(span=50).mean()).shift(1).reindex(b.index, method="ffill").to_numpy(); B = [b[x].to_numpy() for x in AGG]; V = {1: B, -1: [-B[0], -B[2], -B[1], -B[3]]}
    pos = np.append(np.searchsorted(b.index.values, d.index.values), len(b)); mp = np.searchsorted(m.index.values, b.index.values, side="right") - 1; cost = .0004 if sym in ("XAU", "QQQ") else .001; hor = 60 * TF[tf]; rng = np.random.default_rng(4); rows = []
    for i, v, s, y, _, n in syhnaly(h, l, c, sproby=True):
        if v not in ("спроба", "пробиття") or i < 100 or i > len(d) - 5: continue
        O5, H5, L5, C5 = V[s]; Y = y * s; hi, lo = (h, l) if s == 1 else (-l, -h); MH, ML = (mh, ml) if s == 1 else (-ml, -mh); P = []
        if v == "спроба":
            tr = Y + .05 * a[i - 1]; w = H5[pos[i]:pos[i + 1]] >= tr
            if not w.any(): continue
            j = pos[i] + int(w.argmax()); P.append(("вихід за лінію", j, max(tr, O5[j]), lo[i - 3:i].min()))
        else:
            j = pos[i + 1]; P.append(("після закриття", j, O5[j], lo[i - 3:i + 1].min()))
            w = L5[j:j + 10 * TF[tf]] <= Y
            if w.any(): k = j + int(w.argmax()); P.append(("ліміт на поверненні", k, min(Y, O5[k]), Y - .7 * a[i]))
        for nm, j, px, st in P:
            if j < 6000: continue
            q0 = mp[j]; u = ma[q0 - 1]; rgm = MH[q0 - 6:q0].max() - ML[q0 - 6:q0].min(); prot = rgm <= 2.5 * u and abs(MH[q0 - 6:q0].max() - Y) <= 1.5 * u; S = [("робочий ТФ", st - .1 * a[i - 1])]
            if nm == "вихід за лінію": S.append(("молодший ТФ, проторговка" if prot else "молодший ТФ, без проторговки", ML[q0 - 6:q0].min() - .1 * u))
            for sn, x in S:
                r = px - x
                if r <= .0008 * abs(px): continue
                q = r / abs(px); z = rng.integers(max(6000, j - 26000), min(len(b) - 300, j + 26000), 4)
                rows.append((sym, tf, nm, sn, min(n, 4), b.index[j], tr50[j] == s, q, *ugoda(O5, H5, L5, C5, j, px, x, cost, hor), *np.mean([ugoda(O5, H5, L5, C5, k, O5[k], O5[k] - q * abs(O5[k]), cost, hor) for k in z], axis=0)))
    return rows


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if not p.stem.startswith("_") and p.stem != "hvyli_R")
    with Pool(4) as p: R = [r for x in p.map(run, [(s, t) for t in LOW for s in syms], 1) for r in x]
    R = pd.DataFrame(R, columns="sym tf vhid stp n time trend q R2 R3 R5 b2 b3 b5".split()); T = pd.concat([R.groupby(["tf", "vhid", "stp", "n"]).apply(stat, include_groups=False), R[R.n >= 3].groupby(["tf", "vhid", "stp"]).apply(stat, include_groups=False).assign(n_="3+").set_index("n_", append=True)])
    T.reset_index(names=["tf", "vhid", "stp", "dotykiv"]).to_csv(DATA.parent / "docs" / "inv_test3.csv", index=False); print(T[T.index.get_level_values(3) == "3+"].to_string()); print(R[(R.n >= 3) & (R.stp != "молодший ТФ, проторговка")].groupby(["tf", "vhid", "trend"]).apply(stat, include_groups=False).to_string())
    for w, x in (("2023-24", R[R.time < "2025"]), ("2025-26", R[R.time >= "2025"])): print(w); print(x[(x.n >= 3) & (x.stp == "робочий ТФ")].groupby(["tf", "vhid"]).apply(stat, include_groups=False).to_string())
