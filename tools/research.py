#!/usr/bin/env python3
"""Як поводився BTC: режими, глибина корекцій, інформативність подій структури, фільтри, набір позиції."""
import numpy as np, pandas as pd
from core import load, daily_regime, atr, rsi, ema
import backtest as bt
pd.set_option("display.width", 200)
d, reg, S = bt.prepare()
d1 = load("1d"); r = daily_regime(d1); c = d1.close
print("== 1. Режими D1 (з 2020-04)")
x = pd.DataFrame({"t": r.trend, "f7": c.shift(-7) / c - 1, "f1": c.shift(-1) / c - 1}).iloc[100:]
g = x.groupby("t").agg(days=("f1", "size"), avg_next7=("f7", "mean"), med_next7=("f7", "median"), vol=("f1", "std"))
g["share"] = g.days / g.days.sum(); print(g.round(4))
run = (x.t != x.t.shift()).cumsum(); L = x.groupby(run).t.agg(["first", "size"])
print("тривалість безперервного режиму, медіана днів:", L.groupby("first")["size"].median().to_dict())

print("== 2. Корекції D1 (zigzag за закриттями)")
def zigzag(p, th):
    piv, ext, up = [], 0, True
    for i in range(1, len(p)):
        if (up and p[i] > p[ext]) or (not up and p[i] < p[ext]): ext = i
        elif (up and p[i] < p[ext] * (1 - th)) or (not up and p[i] > p[ext] * (1 + th)):
            piv.append(ext); ext, up = i, not up
    return piv
P = c.to_numpy(); z = zigzag(P, .07); T = r.trend.to_numpy()
for sg, name in ((1, "висхідний тренд: відкат униз"), (-1, "низхідний тренд: відскок угору")):
    q = []
    for a, b, e in zip(z, z[1:], z[2:]):
        if sg * (P[b] - P[a]) > 0 and T[b] == sg:
            q.append((abs(P[e] - P[b]) / abs(P[b] - P[a]), abs(P[e] / P[b] - 1), e - b, abs(P[b] / P[a] - 1), b - a))
    q = pd.DataFrame(q, columns=["частка імпульсу", "відкат %", "днів відкат", "імпульс %", "днів імпульс"])
    print(name, "n =", len(q)); print(q.quantile([.25, .5, .75]).round(3).to_string())
    print("  глибше 100% (тренд зламано):", round((q.iloc[:, 0] > 1).mean(), 2))

print("== 3. Події: що раніше, +2 ATR за напрямком чи -2 ATR проти? (без витрат; базова = усі бари того ж режиму)")
def race(s, k=2, m=120):
    out = np.full(s.N, np.nan)
    for i in range(s.start, s.N - 1):
        u, w = s.c[i] + k * s.atr[i], s.c[i] - k * s.atr[i]
        h, l = s.h[i + 1:i + 1 + m] >= u, s.l[i + 1:i + 1 + m] <= w
        a, b = (h.argmax() if h.any() else 9999), (l.argmax() if l.any() else 9999)
        if min(a, b) < 9999: out[i] = a < b
    return out
rows = []
for sg, s in S.items():
    R = race(s); sw = np.array([i > s.start and bt._sweep(s, i) for i in range(s.N)]); ev = s.st["ev"]
    v = np.where(sg == 1, d.volume, d.volume); vr = v / pd.Series(v).rolling(42).mean().to_numpy()
    rs = rsi(s.c)
    E = {"зняття ліквідності": sw, "зняття + обсяг>1.5x": sw & (vr > 1.5), "зняття + RSI<35": sw & (rs < 35),
         "BOS": ev == 1, "BOS + обсяг>1.5x": (ev == 1) & (vr > 1.5), "CHoCH": ev == 2, "CHoCH + обсяг>1.5x": (ev == 2) & (vr > 1.5),
         "RSI<30": rs < 30, "RSI>70": rs > 70}
    for n, m in E.items():
        for tn, tm in (("за трендом", s.trend == 1), ("без тренду", s.trend == 0), ("проти тренду", s.trend == -1)):
            q = m & tm & np.isfinite(R)
            base = np.nanmean(R[tm & (np.arange(s.N) >= s.start)])
            rows.append((n, tn, "L" if sg == 1 else "S", q.sum(), np.mean(R[q]) if q.any() else np.nan, base))
q = pd.DataFrame(rows, columns=["подія", "контекст", "бік", "n", "p", "base"])
q["w"], q["b"] = q.p * q.n, q.base * q.n
k = q.groupby(["подія", "контекст"], sort=False)[["n", "w", "b"]].sum()
k["win"], k["base"] = k.w / k.n, k.b / k.n; k["z"] = (k.win - k.base) / np.sqrt(k.base * (1 - k.base) / k.n)
print(k[["n", "win", "base", "z"]].round(3).to_string())

print("== 4. Funding (середнє за 3 дні) і рух за наступні 7 днів")
if not (bt.DATA / "funding.csv.gz").exists():
    f = None; print("немає даних (спот)")
else:
  f = pd.read_csv(bt.DATA / "funding.csv.gz", parse_dates=["time"]).set_index("time").rate
  fd = f.rolling(9).mean().resample("1D").last()
  y = pd.DataFrame({"f": fd, "n7": c.shift(-7) / c - 1}).dropna()
  y["y"] = np.where(y.index < bt.SPLIT, "20-23", "24-26")
  y["q"] = y.groupby("y").f.transform(lambda v: pd.qcut(v, 5, labels=False))
  print(y.pivot_table(index="q", columns="y", values=["f", "n7"]).round(5).to_string())

print("== 5. Набір позиції на розвороті (CHoCH), вихід trail, у сумі 1R ризику")
for sg_l, sgs in (("L", [1]), ("S", [-1]), ("L+S", [1, -1])):
    out = {k: [] for k in ("усе на зламі", "усе на відкаті 50%", "1/2 злам + 1/2 відкат", "1/2 злам + 1/2 після BOS")}
    for sg in sgs:
        s = S[sg]; busy = -1
        for i in bt._ev(s, (2,)):
            if i <= busy: continue
            m = bt.market(s, i, s.l[s.st["sli"][i]:i + 1].min() - bt.BUF * s.atr[i])
            if not m: continue
            e, _, st, _ = m[0]; A = bt.simulate(s, e, None, st, None, 180)
            if A is None: continue
            busy = A[1]; t = s.idx[i]
            p = bt.pending(s, i, frac=.5)
            B = bt.simulate(s, p[0][0], p[0][1], p[0][2], None, 180) if p and p[0][0] <= A[1] else None
            j = [k for k in range(i + 1, A[1]) if s.st["ev"][k] == 1]
            C = None
            if j:
                m2 = bt.market(s, j[0], s.st["sl"][j[0]] - bt.BUF * s.atr[j[0]])
                if m2: C = bt.simulate(s, m2[0][0], None, m2[0][2], None, 180)
            out["усе на зламі"].append(A[0]); out["усе на відкаті 50%"].append(B[0] if B else np.nan)
            out["1/2 злам + 1/2 відкат"].append(.5 * A[0] + (.5 * B[0] if B else 0))
            out["1/2 злам + 1/2 після BOS"].append(.5 * A[0] + (.5 * C[0] if C else 0))
    for k_, v in out.items():
        v = np.array(v); v = v[np.isfinite(v)]; print(sg_l, k_, {a: round(float(b), 3) for a, b in bt.stats(v).items()})
