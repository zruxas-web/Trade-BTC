#!/usr/bin/env python3
"""Перевірка: сигнали на обрізаній історії мають збігатися з сигналами на повній."""
import numpy as np, pandas as pd
from core import load, daily_regime, map_daily
from backtest import Side, SETUPS, BAR
d, d1 = load("4h"), load("1d")
def side(T, sg):
    a = d[d.index < T]; b = d1[d1.index + pd.Timedelta(days=1) <= T]
    return Side(a, map_daily(daily_regime(b), a.index, BAR), np.zeros(len(a)), sg, 5)
bad = 0
full = {sg: side(d.index[-1] + BAR, sg) for sg in (1, -1)}
F = {(f, sg): list(f(full[sg])) for f in SETUPS for sg in full}
for T in pd.to_datetime(["2021-05-19 08:00", "2022-11-09 16:00", "2024-03-14 04:00", "2025-10-10 20:00", "2026-07-01 12:00"]):
    for sg in (1, -1):
        s = side(T, sg)
        for f in SETUPS:
            a = {(x[0], round(x[2], 4), None if x[1] is None else round(x[1], 4)) for x in f(s)}
            b = {(x[0], round(x[2], 4), None if x[1] is None else round(x[1], 4)) for x in F[f, sg] if x[0] < s.N}
            if a != b: bad += 1; print("РОЗБІЖНІСТЬ", T, sg, f.__name__, len(a ^ b))
print("розбіжностей:", bad)
