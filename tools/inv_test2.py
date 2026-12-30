#!/usr/bin/env python3
"""Перевірка сторінок 6613-6628: ТВХ на рівні, технічний і математичний стоп, 1:3 / 1:5, передумови пробою, запас ходу.
Угоди виконуються по 5m свічках (спірна свічка = стоп), витрати 0.10% (XAU, QQQ 0.04%). Правила вибираємо на 2023-24, перевіряємо на 2025-26.
Порівняння: випадковий вхід поруч у той самий бік із тим самим стопом. Результат: docs/inv_test2.csv"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA
from inv import inv, oznaky, faza
from tekhnika_test import AGG
TG = (2, 3, 5); TF = {"15min": 3, "1h": 12, "4h": 48, "1D": 288}


def ugoda(o, h, l, c, j, px, stop, cost, hor):
    """R для цілей TG; вхід по px на 5m барі j (масиви вже повернуті в лонг)."""
    r = px - stop; e = min(j + hor, len(c) - 1); L, Hh = l[j:e] <= stop, h[j:e]; q = int(L.argmax()) if L.any() else 10**9; k = cost * abs(px) / r
    ls = (min(stop, o[j + q]) - px) / r if 0 < q < 10**9 else -1.0; out = []
    for t in TG:
        w = Hh[1:] >= px + t * r; x = int(w.argmax()) + 1 if w.any() else 10**9
        out.append((t if x < q else ls if q < 10**9 else (c[e] - px) / r) - k)
    return out


def run(job):
    sym, tf = job; b = pd.read_pickle(DATA / "arh" / f"{sym}.pkl"); d = b.resample(tf).agg(AGG).dropna(); D = b.resample("1D").agg(AGG).dropna()
    if len(d) < 400: return []
    o, h, l, c = (d[x].to_numpy() for x in AGG); B = [b[x].to_numpy() for x in AGG]; V = {1: B, -1: [-B[0], -B[2], -B[1], -B[3]]}; ti = b.index.values; pos = np.searchsorted(ti, d.index.values); pos = np.append(pos, len(b))
    rg = (D.high - D.low); zd = rg.rolling(20).median().shift(1); dd = pd.Series(D.index, index=D.index).reindex(b.index, method="ffill"); do = D.open.reindex(b.index, method="ffill").to_numpy(); Z = zd.reindex(b.index, method="ffill").to_numpy()
    cl = b.groupby(dd.values).low.cummin().to_numpy(); ch = b.groupby(dd.values).high.cummax().to_numpy(); EM = D.close.ewm(span=50).mean(); tr50 = np.sign(D.close - EM).shift(1).reindex(b.index, method="ffill").to_numpy(); cost = .0004 if sym in ("XAU", "QQQ") else .001; hor = 60 * TF[tf]; rng = np.random.default_rng(3); rows = []
    E, _, a, _ = inv(h, l, c, sproby=True)
    for e in E:
        i, s, v = e["i"], e["s"], e["vid"]
        if i < 100 or i > len(d) - 5 or v == "дзеркало": continue
        O5, H5, L5, C5 = V[s]; Y = e["y"] * s
        if v == "спроба":                                                          # ТВХ: стоп-ордер одразу за рівнем
            tr = Y + .05 * a[i - 1]; w = H5[pos[i]:pos[i + 1]] >= tr
            if not w.any(): continue
            j = pos[i] + int(w.argmax()); px = max(tr, O5[j]); z = oznaky(h, l, c, a, i - 1, e["y"], s, e["lp"])
        else:                                                                       # після закриття свічки
            j = pos[i + 1]; px = O5[j]; z = oznaky(h, l, c, a, i - 1, e["y"], s if v == "пробій" else -s, e.get("lp"))
            if v == "пробій": z["stop"] = s * min((l if s == 1 else -h)[i - 5:i + 1]) - s * .1 * a[i]
            else: z["stop"] = e["stop"]
        if j < 6000 or not np.isfinite(Z[j]): continue
        jj = max(j - 1, 0); used = (Y - (cl[jj] if s == 1 else -ch[jj])) / Z[j] if v in ("спроба", "пробій") else ((ch[jj] if s == -1 else -cl[jj]) - (cl[jj] if s == -1 else -ch[jj])) / Z[j]
        bx = h[i - 12:i].max() - l[i - 12:i].min()
        for nm, st in (("технічний", z["stop"] * s), ("15% денного", px - .15 * Z[j])):
            r = px - st
            if r <= .0008 * abs(px): continue
            q = r / abs(px); x = rng.integers(max(6000, j - 26000), min(len(b) - 300, j + 26000), 4); base = np.mean([ugoda(O5, H5, L5, C5, k, O5[k], O5[k] - q * abs(O5[k]), cost, hor) for k in x], axis=0)
            rows.append((sym, tf, v, nm, s, min(e["n"], 5), e["faz"], z["kontakt"], z["bary"], z["pidzh"], z["retest"], z["slabka"], z["pidhvat"], z["bezlp"], tr50[j] == s, used, e.get("nx", np.inf) / r, bx / r, b.index[j], q, *ugoda(O5, H5, L5, C5, j, px, st, cost, hor), *base))
    return rows


def atrden(sym):
    """Денний запас вичерпано: що раніше, назад на 30% денного ходу чи ще 30% далі? Окремо до 12:00 UTC і біля рівня 4h."""
    b = pd.read_pickle(DATA / "arh" / f"{sym}.pkl"); d = b.resample("1D").agg(AGG).dropna(); z = (d.high - d.low).rolling(20).median().shift(1); a4 = b.resample("4h").agg(AGG).dropna(); out = []
    H, L, C = (b[x].to_numpy() for x in ("high", "low", "close")); st = np.searchsorted(b.index.values, d.index.values); cc = d.close.to_numpy(); hh, ll = d.high.to_numpy(), d.low.to_numpy()
    for k in range(25, len(d) - 3):
        p, e, Q = st[k], st[k + 1], z.iloc[k]; mx, mn = np.maximum.accumulate(H[p:e]), np.minimum.accumulate(L[p:e]); w = mx - mn >= Q
        if not w.any(): continue
        j = p + int(w.argmax()); s = 1 if H[j] == mx[j - p] and L[j] > mn[j - p] else -1; px = (mn[j - p] + Q) if s == 1 else (mx[j - p] - Q); f = lambda x: int(x.argmax()) if x.any() else 10**9
        up, dn = f(H[j + 1:j + 900] >= px + .3 * Q), f(L[j + 1:j + 900] <= px - .3 * Q); 
        if up == dn: continue
        nak = hh[k - 6:k].max() - ll[k - 6:k].min() <= 3 * Q
        out.append((b.index[j].hour < 12, nak, (dn < up) if s == 1 else (up < dn)))
    return out


UMOVY = {"усі": lambda x: x.n > 0, "дотиків 3+": lambda x: x.n >= 3, "дотиків 2": lambda x: x.n == 2, "накопичення": lambda x: x.faz == 1, "реалізація": lambda x: x.faz == 2, "контакт з рівнем 80%+": lambda x: x.kontakt >= .8, "контакт до 20%": lambda x: x.kontakt <= .2,
         "малі бари": lambda x: x.bary < .8, "великі бари": lambda x: x.bary > 1.2, "піджаття": lambda x: x.pidzh, "ретест": lambda x: x.retest, "слабка реакція": lambda x: x.slabka, "підхват 50%": lambda x: x.pidhvat, "немає реакції на ЛП": lambda x: x.bezlp,
         "передумов 0": lambda x: x.bal == 0, "передумов 1": lambda x: x.bal == 1, "передумов 2": lambda x: x.bal == 2, "передумов 3+": lambda x: x.bal >= 3, "запас дня є (до 50%)": lambda x: x.used < .5, "запас дня вичерпано": lambda x: x.used > 1,
         "до рівня 3R+": lambda x: x.nx >= 3, "до рівня менше 3R": lambda x: x.nx < 3, "за трендом дня": lambda x: x.trend, "проти тренду дня": lambda x: ~x.trend.astype(bool), "3+ дотики, за трендом": lambda x: (x.n >= 3) & x.trend,
         "3+ дотики, передумова": lambda x: (x.n >= 3) & (x.bal >= 1), "3+ дотики, до рівня 3R+": lambda x: (x.n >= 3) & (x.nx >= 3), "весь алгоритм": lambda x: (x.n >= 3) & (x.bal >= 1) & (x.used < 1) & (x.nx >= 3)}


def stat(g, k=3):
    x = g[f"R{k}"] - g[f"b{k}"]; w = x.groupby(g.time.dt.to_period("W").values).agg(["sum", "size"]); n = len(w); m = x.mean(); se = np.sqrt(((w["sum"] - m * w["size"]) ** 2).sum() * n / max(n - 1, 1)) / len(g)
    return pd.Series(dict(n=len(g), stop=round(100 * g.q.median(), 2), win3=round(100 * (g.R3 > 1).mean(), 1), R2=round(g.R2.mean(), 2), R3=round(g.R3.mean(), 2), R5=round(g.R5.mean(), 2), rnd3=round(g.b3.mean(), 2), d=round(m, 2), t=round(m / max(se, 1e-9), 1)))


if __name__ == "__main__":
    syms = sorted(p.stem for p in (DATA / "arh").glob("*.pkl") if not p.stem.startswith("_") and p.stem != "hvyli_R")
    with Pool(4) as p: A = p.map_async(run, [(s, t) for t in TF for s in syms], 1); W = p.map_async(atrden, syms); R = [r for x in A.get() for r in x]; W = [r for x in W.get() for r in x]
    R = pd.DataFrame(R, columns="sym tf vid stp s n faz kontakt bary pidzh retest slabka pidhvat bezlp trend used nx box time q R2 R3 R5 b2 b3 b5".split()); R.to_pickle(DATA / "arh" / "_inv2.pkl"); W = pd.DataFrame(W, columns=["do_obidu", "nakop", "nazad"])
    T = R[R.stp == "технічний"].copy(); T["bal"] = T[["pidzh", "retest", "slabka", "pidhvat", "bezlp"]].sum(axis=1); G = []
    for (v, tf), g in T.groupby(["vid", "tf"]):
        for k, f in UMOVY.items():
            x = g[f(g)]
            if len(x) < 30: continue
            y = [x[x.time < "2025"], x[x.time >= "2025"]]; G.append(dict(vid=v, tf=tf, umova=k, **stat(x), **{f"{m}_{w}": round(z, 2) for q, w in zip(y, ("2023_24", "2025_26")) for m, z in (("n", len(q)), ("R3", q.R3.mean()), ("d", (q.R3 - q.b3).mean()))}))
    G = pd.DataFrame(G); G.to_csv(DATA.parent / "docs" / "inv_test2.csv", index=False); print(G[(G.tf != "15min") & G.vid.isin(["пробій", "спроба"]) & ~((G.tf == "1D") & (G.vid == "спроба"))].to_string(index=False))
    print(R.groupby(["vid", "stp", "tf"]).apply(stat, include_groups=False).to_string()); print("\n# Денний запас вичерпано: частка «назад раніше», %"); print(W.groupby(["do_obidu", "nakop"]).nazad.agg(["size", "mean"]).round(3).to_string())
