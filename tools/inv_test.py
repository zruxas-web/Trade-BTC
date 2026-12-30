#!/usr/bin/env python3
"""Перевірка правил INV на історії (data/arh). Вхід на наступній свічці, ціль 2R, витрати 0.10% (XAU, QQQ 0.04%).
Порівняння: випадковий вхід поруч у той самий бік. Результат: docs/inv_test.csv"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA, atr
from inv import inv
from tekhnika import syhnaly
from tekhnika_test import res, AGG
NR = 5


def run(job):
    sym, tf = job; d = pd.read_pickle(DATA / "arh" / f"{sym}.pkl").resample(tf).agg(AGG).dropna(); o, h, l, c = (d[x].to_numpy() for x in AGG); N = len(d); rng = np.random.default_rng(5); cost = .0004 if sym in ("XAU", "QQQ") else .001
    if N < 400: return []
    V = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}; rows = []; E = inv(h, l, c)[0]
    E += [dict(i=i, vid="наклонка: " + ("пробій" if v == "пробиття" else "дотик"), s=s, y=y, stop=st, n=n, typ="", faz=0, vprytul=False, zakol=0) for i, v, s, y, st, n in syhnaly(h, l, c) if v != "рівень"]
    for e in E:
        i, s = e["i"], e["s"]
        if i < 200 or i >= N - 2: continue
        r = (o[i + 1] - e["stop"]) * s
        if r <= .1 * abs(o[i + 1] - e["y"]) or r <= 0: continue
        q = r / o[i + 1]; b = [res(*V[s], x, q * o[x], cost) for x in rng.integers(max(200, i - 1500), min(N - 2, i + 1500), NR)]
        rows.append((sym, tf, e["vid"], s, min(e["n"], 5), e["typ"], e["faz"], e["vprytul"], d.index[i], q, res(*V[s], i + 1, r, cost), np.mean(b)))
    return rows


def tverdzh(job):
    """Самі твердження конспекту: чи частіше ПРОБІЙ, ніж ВІДБІЙ, коли ціна прийшла до рівня в такій фазі; що далі після сильного руху."""
    sym, tf = job; d = pd.read_pickle(DATA / "arh" / f"{sym}.pkl").resample(tf).agg(AGG).dropna(); h, l, c = (d[x].to_numpy() for x in ("high", "low", "close")); a = atr(h, l, c); N = len(d); out = []
    for i in range(200, N - 300):                                                    # імбаланс: 5+ ATR за 10 свічок; чи перекриють 50% і 100% раніше, ніж рух подвоїться
        m = c[i] - c[i - 10]
        if abs(m) < 5 * a[i] or (out and i - out[-1][1] < 20): continue
        s = np.sign(m); w = (c[i + 1:i + 300] - c[i]) * s / abs(m); f = lambda x: int(x.argmax()) if x.any() else 10**9
        out.append((tf, i, f(w <= -.5) < f(w >= .5), (w <= -.5).any(), (w <= -1).any()))
    return out


def stat(g):
    w = g.groupby(g.time.dt.to_period("W")).d.agg(["sum", "size"]); n = len(w); m = g.d.mean(); se = np.sqrt(((w["sum"] - m * w["size"]) ** 2).sum() * n / max(n - 1, 1)) / len(g); y = g.groupby(g.time.dt.year).d.mean()
    return pd.Series(dict(n=len(g), win=round(100 * (g.R > 0).mean(), 1), stop=round(100 * g.q.median(), 2), R=round(g.R.mean(), 3), rnd=round(g.rnd.mean(), 3), d=round(m, 3), t=round(m / max(se, 1e-9), 2), roky=f"{(y > 0).sum()}/{len(y)}"))


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if not p.stem.startswith("_") and p.stem != "hvyli_R"); J = [(s, t) for t in ("15min", "1h", "4h", "1D") for s in syms]
    with Pool(4) as p: A = p.map_async(run, J, 1); B = p.map_async(tverdzh, [j for j in J if j[1] != "15min"], 1); R = [r for x in A.get() for r in x]; I = [r for x in B.get() for r in x]
    R = pd.DataFrame(R, columns="sym tf vid s n typ faz vpr time q R rnd".split()); R["d"] = R.R - R.rnd; S = lambda g, by: g.groupby(by).apply(stat, include_groups=False)
    T = {"усі": S(R, ["vid", "tf"]), "пробій за фазою": S(R[R.vid == "пробій"], ["tf", "faz"]), "пробій впритул": S(R[R.vid == "пробій"], ["tf", "vpr"]), "відбій за фазою": S(R[R.vid.isin(["відбій", "ЛП"])], ["vid", "tf", "faz"]),
         "дотиків перед пробоєм": S(R[R.vid == "пробій"], ["tf", "n"]), "наклонка пробій, дотиків": S(R[R.vid == "наклонка: пробій"], ["tf", "n"]), "тип рівня": S(R[R.vid.isin(["пробій", "відбій"])], ["vid", "tf", "typ"])}
    for k, v in T.items(): print("\n#", k); print(v.to_string())
    pd.concat([v.reset_index(names=[f"a{j}" for j in range(v.index.nlevels)]).assign(tabl=k) for k, v in T.items()]).to_csv(DATA.parent / "docs" / "inv_test.csv", index=False)
    z = R[R.vid.isin(["пробій", "відбій", "ЛП"])]; print("\n# Частка пробоїв серед усіх приходів до рівня, %"); print((100 * z.assign(p=z.vid == "пробій").groupby(["tf", "faz"]).p.agg(["mean"])).round(1).unstack().to_string())
    print("\n# Після сильного руху (5+ ATR за 10 свічок)"); print(pd.DataFrame(I, columns="tf i first50 p50 p100".split()).groupby("tf").agg(n=("i", "size"), nazad50_ranishe_vpered50=("first50", "mean"), perekryto50=("p50", "mean"), perekryto100=("p100", "mean")).round(2).to_string())
