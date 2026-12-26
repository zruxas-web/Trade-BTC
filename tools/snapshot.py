#!/usr/bin/env python3
"""Знімок ринку BTC: режим D1, структура 4h, рівні ліквідності, флет, OI, свіжі сигнали.

python3 tools/snapshot.py [--live data/live_4h.csv]
live = 4h свічки з Twelve Data (datetime;open;high;low;close, UTC). Незакрита свічка
використовується лише як поточна ціна. Обсягу в live немає.
"""
import argparse
import numpy as np
import pandas as pd
import backtest as bt
from core import DATA, load, ema, rsi, daily_regime, map_daily

BAR = pd.Timedelta(hours=4)
NAMES = {"pullback_ema": "відкат до EMA50 4h за трендом", "bos_break": "BOS за трендом",
         "sweep_with_trend": "зняття ліквідності за трендом", "sweep_counter": "зняття ліквідності проти тренду",
         "choch_break": "CHoCH (злам, можливий розворот)", "range_sweep": "зняття межі флету",
         "range_touch": "дотик межі флету", "donchian": "пробій 20-денного екстремуму"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--live")
    a = a.parse_args()
    now = pd.Timestamp.now("UTC").tz_localize(None)
    d, d1 = load("4h"), load("1d")
    price, src = d.close.iloc[-1], "архів Binance"
    if a.live:
        x = pd.read_csv(a.live, sep=";", parse_dates=["datetime"]).set_index("datetime").sort_index()
        price, src = x.close.iloc[-1], f"Twelve Data, свічка {x.index[-1]}"
        x = x[(x.index > d.index[-1]) & (x.index + BAR <= now)]
        d = pd.concat([d, x])
        if (d.index.to_series().diff().dropna() != BAR).any():
            raise SystemExit("Розрив між архівом і live: візьми більше свічок (outputsize) з Twelve Data")
        g = d[d.index >= d1.index[-1] + pd.Timedelta(days=1)].groupby(lambda t: t.normalize())
        full = [(k, v) for k, v in g if len(v) == 6]
        if full:
            d1 = pd.concat([d1, pd.DataFrame({k: dict(open=v.open.iloc[0], high=v.high.max(), low=v.low.min(),
                                                      close=v.close.iloc[-1]) for k, v in full}).T])
    age = (now - d.index[-1] - BAR).total_seconds() / 3600
    print(f"ЦІНА {price:,.0f} ({src}) | остання закрита 4h: {d.index[-1]} UTC, {age:.1f} год тому")
    if age > 5:
        print("!! ДАНІ ЗАСТАРІЛІ: додай --live")

    reg = daily_regime(d1)
    r = reg.iloc[-1]
    c1 = d1.close.to_numpy()
    print(f"\nРЕЖИМ D1: {({1: 'ВИСХІДНИЙ', -1: 'НИЗХІДНИЙ', 0: 'ПЕРЕХІДНИЙ'})[int(r.trend)]} "
          f"({(reg.trend[::-1] != r.trend).values.argmax()} дн.) | EMA50 {r.ema50:,.0f} | EMA200 {ema(c1, 200)[-1]:,.0f} "
          f"| ADX {r.adx:.0f}{' (<20: флет можливий)' if r.adx < 20 else ''} | RSI {rsi(c1)[-1]:.0f}")

    idx = d.index.append(pd.DatetimeIndex([d.index[-1] + BAR]))   # фіктивний наступний бар для входу
    lc = d.close.iloc[-1]
    d2 = pd.concat([d, pd.DataFrame(dict(open=lc, high=lc, low=lc, close=lc), index=idx[-1:])])
    rg = map_daily(reg, d2.index, BAR)
    S = {sg: bt.Side(d2, rg, np.zeros(len(d2)), sg, 5) for sg in (1, -1)}
    s = S[1]
    i = s.N - 2
    st = s.st
    print(f"СТРУКТУРА 4h: {({1: 'бичача', -1: 'ведмежа', 0: '?'})[st['state'][i]]} | ATR {s.atr[i]:,.0f} "
          f"({100 * s.atr[i] / lc:.1f}%) | EMA50 {s.ema50[i]:,.0f} | RSI {rsi(s.c)[i]:.0f}")
    print("останні події (час закриття свічки, UTC):")
    lab = {1: "BOS вгору", 2: "CHoCH вгору", -1: "BOS вниз", -2: "CHoCH вниз"}
    for k in np.flatnonzero(st["ev"][:i + 1])[-6:]:
        print(f"  {s.idx[k] + BAR}  {lab[st['ev'][k]]} через {st['lvl'][k]:,.0f}")

    print("\nЛІКВІДНІСТЬ: незняті свінги 4h (за 90 днів)")
    n, lo = 5, max(i - 540, 5)
    up, dn = [], []
    for p in range(lo, i - n + 1):
        if s.h[p] == s.h[p - n:p + n + 1].max() and s.h[p + 1:i + 1].max() < s.h[p]:
            up.append((s.h[p], s.idx[p]))
        if s.l[p] == s.l[p - n:p + n + 1].min() and s.l[p + 1:i + 1].min() > s.l[p]:
            dn.append((s.l[p], s.idx[p]))
    for t, q in (("вище", sorted(up)[:6][::-1]), ("нижче", sorted(dn)[::-1][:6])):
        for v, w in q:
            print(f"  {t} {v:>9,.0f} ({100 * (v / price - 1):+.1f}%)  {w:%Y-%m-%d %H:%M}")
    wk = d1.resample("W-SUN").agg({"high": "max", "low": "min"})
    mo = d1.resample("ME").agg({"high": "max", "low": "min"})
    pw, pm = wk[wk.index < d1.index[-1].normalize()].iloc[-1], mo[mo.index < d1.index[-1].normalize()].iloc[-1]
    print(f"  мин. тиждень {pw.low:,.0f} - {pw.high:,.0f} | мин. місяць {pm.low:,.0f} - {pm.high:,.0f}")

    j = i + 1
    print(f"\nДІАПАЗОН 10 днів: {s.rmin[j]:,.0f} - {s.rmax[j]:,.0f}, ціна на "
          f"{100 * (price - s.rmin[j]) / (s.rmax[j] - s.rmin[j]):.0f}% висоти | "
          f"{'ФЛЕТ за правилами' if bt._range(s, i) else 'не флет за правилами'}")
    f = DATA / "oi.csv.gz"
    if f.exists():
        m = pd.read_csv(f, parse_dates=["create_time"]).set_index("create_time")
        o = m.sum_open_interest
        ch = lambda k: 100 * (o.iloc[-1] / o.asof(o.index[-1] - pd.Timedelta(days=k)) - 1)
        print(f"OPEN INTEREST (Binance, на {o.index[-1]}): {o.iloc[-1]:,.0f} BTC | 1д {ch(1):+.1f}% | 7д {ch(7):+.1f}% "
              f"| лонг/шорт акаунтів {m.count_long_short_ratio.iloc[-1]:.2f}")

    print("\nСИГНАЛИ за останні 6 закритих свічок (кандидати, не команда входити):")
    got = False
    for fn in bt.SETUPS:
        if fn.__name__ not in NAMES:
            continue
        for sg, q in S.items():
            for e, px, stop, _ in fn(q):
                if e >= s.N - 6 and px is None:
                    got = True
                    print(f"  {s.idx[e]} {'ЛОНГ' if sg == 1 else 'ШОРТ'} {NAMES[fn.__name__]}: "
                          f"вхід ~{abs(q.o[e]):,.0f}, стоп {abs(stop):,.0f} ({100 * (q.o[e] - stop) / abs(q.o[e]):.1f}%)"
                          f"{'' if q.l[e:i + 1].min(initial=np.inf) > stop else '  -> СТОП УЖЕ ЗАЧЕПЛЕНО'}")
    if not got:
        print("  немає")


if __name__ == "__main__":
    main()
