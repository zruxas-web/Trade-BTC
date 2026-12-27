#!/usr/bin/env python3
"""Бектест свінг-сетапів на BTCUSDT perpetual, 4h (фільтр режиму D1).

Чесність: параметри задані ДО запуску і не підбиралися; вхід на відкритті наступного бару
або лімітом; якщо в барі зачеплені і стоп, і ціль, рахується стоп; комісія + прослизання
0.07% на сторону; фактичний funding; контроль: випадкові входи з тим самим стопом і режимом.
R = результат у частках початкового ризику.   Запуск: python3 tools/backtest.py
"""
import argparse
import numpy as np
import pandas as pd
from core import ASSET, DATA, ROOT, load, ema, atr, rsi, adx, daily_regime, map_daily, structure

COST = 0.0007
BUF = 0.25             # запас за стопом, ATR
SPLIT = pd.Timestamp("2024-01-01")
BAR = pd.Timedelta(hours=4)
EXITS = {"2R": (2, 90), "3R": (3, 90), "trail": (None, 180)}   # (ціль у R, макс. барів)


class Side:
    """Дані для лонгів; шорт = той самий код на дзеркальних (від'ємних) цінах."""
    def __init__(s, d, reg, fund, sign, n):
        s.sign, s.idx = sign, d.index
        s.o, s.c = sign * d.open.to_numpy(), sign * d.close.to_numpy()
        hi, lo = d.high.to_numpy(), d.low.to_numpy()
        s.h, s.l = (hi, lo) if sign == 1 else (-lo, -hi)
        s.atr = atr(s.h, s.l, s.c)
        s.ema50 = ema(s.c, 50)
        s.trend = sign * reg.trend.to_numpy()
        s.adx = reg.adx.to_numpy()
        s.cumf = sign * fund
        s.st = structure(s.h, s.l, s.c, n)
        s.N = len(d)
        s.start = 600                                     # прогрів: 100 днів
        s.rmin = pd.Series(s.l).rolling(60).min().shift(1).to_numpy()
        s.rmax = pd.Series(s.h).rolling(60).max().shift(1).to_numpy()


# ---------- сетапи: повертають [(бар входу, ціна або None=open, стоп, ціль або None)] ----------
def ok(s, i, px, stop):
    return 0.5 * s.atr[i] <= px - stop <= 6 * s.atr[i]


def market(s, i, stop, tgt=None):
    if i + 1 < s.N and ok(s, i, s.c[i], stop):
        return [(i + 1, None, stop, tgt)]
    return []


def pending(s, i, frac=None, level=None, life=30):
    """Ліміт після пробою i: на відкаті frac від імпульсу або на рівні level."""
    j0 = s.st["sli"][i]
    if j0 < 0:
        return []
    L, H = s.l[j0:i + 1].min(), s.h[j0:i + 1].max()
    stop = L - BUF * s.atr[i]
    for k in range(i + 1, min(i + 1 + life, s.N)):
        px = level if level is not None else H - frac * (H - L)
        if s.l[k] <= px:
            px = min(px, s.o[k])
            return [(k, px, stop, None)] if ok(s, i, px, stop) else []
        H = max(H, s.h[k])
    return []


def pullback_ema(s):
    for i in range(s.start, s.N):
        if s.trend[i] == 1 and s.l[i - 2:i + 1].min() <= s.ema50[i] and s.c[i] > s.h[i - 1] and s.c[i] > s.ema50[i]:
            yield from market(s, i, s.l[i - 9:i + 1].min() - BUF * s.atr[i])


def _ev(s, kinds, trend=None):
    for i in range(s.start, s.N):
        if s.st["ev"][i] in kinds and (trend is None or s.trend[i] == trend):
            yield i


def pullback_fib(s):
    for i in _ev(s, (1, 2), 1):
        yield from pending(s, i, frac=0.5)


def bos_break(s):
    for i in _ev(s, (1,), 1):
        yield from market(s, i, s.st["sl"][i] - BUF * s.atr[i])


def bos_retest(s):
    for i in _ev(s, (1,), 1):
        yield from pending(s, i, level=s.st["lvl"][i])


def _sweep(s, i):
    L = s.st["sl"][i]
    return s.l[i] < L < s.c[i] and s.l[s.st["sli"][i] + 1:i].min(initial=np.inf) >= L


def _sweeps(s, trend):
    for i in range(s.start, s.N):
        if s.trend[i] == trend and _sweep(s, i):
            yield from market(s, i, s.l[i] - BUF * s.atr[i])


def sweep_with_trend(s):
    yield from _sweeps(s, 1)


def sweep_counter(s):
    yield from _sweeps(s, -1)


def choch_break(s):
    for i in _ev(s, (2,)):
        yield from market(s, i, s.l[s.st["sli"][i]:i + 1].min() - BUF * s.atr[i])


def choch_pullback(s):
    for i in _ev(s, (2,)):
        yield from pending(s, i, frac=0.5)


def sweep_choch(s):
    sw = np.array([i > s.start and _sweep(s, i) for i in range(s.N)])
    for i in _ev(s, (2,)):
        if sw[i - 20:i + 1].any():
            yield from pending(s, i, frac=0.5)


def _range(s, i):
    w = s.rmax[i] - s.rmin[i]
    return s.adx[i] < 20 and 3 * s.atr[i] <= w <= 12 * s.atr[i]


def range_sweep(s):
    for i in range(s.start, s.N):
        if _range(s, i) and s.l[i] < s.rmin[i] < s.c[i]:
            yield from market(s, i, s.l[i] - BUF * s.atr[i], ("mid", (s.rmin[i] + s.rmax[i]) / 2, s.rmax[i]))


def range_touch(s):
    for i in range(s.start, s.N):
        w = s.rmax[i] - s.rmin[i]
        if _range(s, i) and s.rmin[i] <= s.l[i] <= s.rmin[i] + .1 * w and s.c[i] > s.o[i]:
            yield from market(s, i, s.rmin[i] - .5 * s.atr[i], ("mid", (s.rmin[i] + s.rmax[i]) / 2, s.rmax[i]))


def donchian(s):
    """Еталон: пробій 20-денного максимуму."""
    r = pd.Series(s.h).rolling(120).max().shift(1).to_numpy()
    for i in range(s.start, s.N):
        if s.c[i] > r[i] and s.c[i - 1] <= r[i - 1]:
            yield from market(s, i, s.c[i] - 3 * s.atr[i])


SETUPS = [pullback_ema, pullback_fib, bos_break, bos_retest, sweep_with_trend, sweep_counter,
          choch_break, choch_pullback, sweep_choch, range_sweep, range_touch, donchian]


# ---------- виконання ----------
def simulate(s, e, px, stop, tgt_r=None, maxb=90, tgt_px=None):
    """-> (R чистими, бар виходу)"""
    lim = px is not None
    px = s.o[e] if px is None else px
    risk = px - stop
    if risk <= 0:
        return None
    tgt = tgt_px if tgt_px is not None else (px + tgt_r * risk if tgt_r else np.inf)
    trail = tgt == np.inf
    end = min(e + maxb, s.N - 1)
    out, x = None, end
    if trail:
        cur = stop
        for k in range(e, end + 1):
            if s.l[k] <= cur:
                out, x = min(cur, s.o[k]) if k > e else cur, k
                break
            if k > e and s.st["sli"][k] > e - 5:
                cur = max(cur, s.st["sl"][k] - BUF * s.atr[k])
    else:
        l, h = s.l[e:end + 1], s.h[e:end + 1]
        a = np.flatnonzero(l <= stop)
        th = h >= tgt
        if lim:
            th[0] = False                                  # порядок усередині бару невідомий
        b = np.flatnonzero(th)
        ia, ib = (a[0] if len(a) else 10**9), (b[0] if len(b) else 10**9)
        if ia < 10**9 and ia <= ib:
            x = e + ia
            out = min(stop, s.o[x]) if ia > 0 else stop
        elif ib < 10**9:
            x = e + ib
            out = max(tgt, s.o[x])
    if out is None:
        out = s.c[end]
    fund = (s.cumf[x] - s.cumf[e]) * abs(px)
    return (out - px - COST * (abs(px) + abs(out)) - fund) / risk, x


def run(s, fn, exit_):
    tgt, maxb = EXITS.get(exit_, (None, 90))
    rows, busy = [], -1
    for e, px, stop, rng in sorted(fn(s), key=lambda t: t[0]):
        if e <= busy:
            continue
        p = s.o[e] if px is None else px
        tp = None
        if exit_ == "mid":
            tp = rng[1]
        elif exit_ == "opp":
            tp = rng[2]
        if tp is not None and tp - p < 0.8 * (p - stop):    # ціль занадто близько
            continue
        r = simulate(s, e, px, stop, tgt, maxb, tp)
        if r is None:
            continue
        busy = r[1]
        rows.append((s.idx[e], s.sign, r[0], e, r[1], (p - stop) / s.atr[e - 1], (p - stop) / abs(p),
                     s.trend[e - 1], np.nan if tp is None else (tp - p) / (p - stop)))
    return pd.DataFrame(rows, columns=["time", "side", "R", "e", "x", "satr", "spct", "trend", "tr"])


def baseline(s, t, exit_, rng, m=60):
    """Середній R випадкових входів: той самий бік, стоп в ATR, ціль, період і режим D1."""
    tgt, maxb = EXITS.get(exit_, (None, 90))
    cut = s.idx.searchsorted(SPLIT)
    out = np.empty((len(t), m))
    bars = np.arange(s.start, s.N - 1)
    pools = {}
    for j, r in enumerate(t.itertuples()):
        k = (r.e < cut, r.trend)
        if k not in pools:
            pools[k] = bars[((bars < cut) == k[0]) & (s.trend[bars] == k[1])]
        for q, i in enumerate(rng.choice(pools[k], m)):
            p = s.o[i + 1]
            d = r.satr * s.atr[i]
            tp = p + r.tr * d if r.tr == r.tr else None
            out[j, q] = simulate(s, i + 1, None, p - d, tgt, maxb, tp)[0]
    return out


def stats(r):
    if len(r) == 0:
        return dict(n=0)
    r = np.asarray(r)
    g, b = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumprod(1 + .01 * r)
    dd = (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min()
    return dict(n=len(r), win=100 * (r > 0).mean(), avgR=r.mean(), PF=g / b if b else np.inf,
                t=r.mean() / r.std(ddof=1) * len(r) ** .5 if len(r) > 2 else np.nan, dd1=100 * dd)


def prepare(n=5):
    d, reg = load("4h"), daily_regime(load("1d"))
    reg = map_daily(reg, d.index, BAR)
    if not (DATA / "funding.csv.gz").exists():                 # спот PAXG: funding немає
        return d, reg, {sg: Side(d, reg, np.zeros(len(d)), sg, n) for sg in (1, -1)}
    f = pd.read_csv(DATA / "funding.csv.gz", parse_dates=["time"]).set_index("time").rate
    last = f.index[-1]
    ext = pd.date_range(last + pd.Timedelta(hours=8), d.index[-1], freq="8h")
    f = pd.concat([f, pd.Series(f[-90:].mean(), index=ext)])   # місяць без архіву: середнє за 30 днів
    cum = f.cumsum().reindex(d.index, method="ffill").fillna(0).to_numpy()
    return d, reg, {sg: Side(d, reg, cum, sg, n) for sg in (1, -1)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--swing", type=int, default=5)
    a.add_argument("--no-baseline", action="store_true")
    a = a.parse_args()
    d, reg, S = prepare(a.swing)
    rng = np.random.default_rng(7)
    rows, trades = [], []
    for fn in SETUPS:
        exits = ["mid", "opp", "2R"] if fn.__name__.startswith("range") else list(EXITS)
        for ex in exits:
            T = {sg: run(S[sg], fn, ex) for sg in S}
            B = {} if a.no_baseline else {sg: baseline(S[sg], T[sg], ex, rng) for sg in S}
            for lab, sgs in (("L", [1]), ("S", [-1]), ("L+S", [1, -1])):
                t = pd.concat([T[g] for g in sgs])
                b = np.vstack([B[g] for g in sgs]) if B else None
                o = np.argsort(t.time.to_numpy())
                t = t.iloc[o]
                tr = (t.time < SPLIT).to_numpy()
                row = dict(setup=fn.__name__, exit=ex, side=lab, **stats(t.R))
                row["R_20_23"], row["R_24_26"] = t.R[tr].mean(), t.R[~tr].mean()
                row["n_24_26"] = int((~tr).sum())
                if b is not None:
                    b = b[o]
                    boot = np.array([b[np.arange(len(b)), rng.integers(0, b.shape[1], len(b))].mean() for _ in range(2000)])
                    row["rnd"], row["p_rnd"] = b.mean(), (boot >= t.R.mean()).mean()
                rows.append(row)
            trades.append(pd.concat(T.values()).assign(setup=fn.__name__, exit=ex))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    print(res.round(3).to_string(index=False))
    if a.swing == 5 and not a.no_baseline:
        res.round(4).to_csv(ROOT / "docs" / ("backtest_results.csv" if ASSET == "btc" else f"backtest_results_{ASSET}.csv"), index=False)
    return res, pd.concat(trades)


if __name__ == "__main__":
    main()
