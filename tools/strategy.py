"""Стратегія користувача -> сигнали на закритті 4h.

ТРЕНД     корекція за трендом D1, що завершилась на 4h (відкат до EMA50, зняття ліквідності, CHoCH)
          або продовження: BOS за трендом (місце для докупки)
ФЛЕТ      відскок від межі 10-денного діапазону (ADX D1 < 20)
РОЗВОРОТ  CHoCH чи зняття ліквідності проти тренду D1: перша половина;
          перший BOS у новий бік після CHoCH: друга половина (докупка)
Детектори ті самі, що в backtest.py, тому статистика в сигналі стосується саме цього входу.
"""
import numpy as np
import pandas as pd
import backtest as bt
from core import DATA, daily_regime, map_daily

H4 = pd.Timedelta(hours=4)
PAUSE = pd.Timedelta(hours=24)       # та сама ідея в той самий бік не частіше
RULES = [                            # (назва, детектор, стратегія, сила: вища перекриває нижчу)
    ("CHoCH: злам структури", bt.choch_break, None, 4),
    ("зняття ліквідності", bt.sweep_with_trend, "ТРЕНД", 3),
    ("відкат до EMA50 4h завершився", bt.pullback_ema, "ТРЕНД", 2),
    ("BOS: продовження, місце для докупки", bt.bos_break, "ТРЕНД", 1),
    ("зняття ліквідності", bt.sweep_counter, "РОЗВОРОТ", 3),
    ("зняття межі й повернення", bt.range_sweep, "ФЛЕТ", 3),
    ("відскок від межі", bt.range_touch, "ФЛЕТ", 2),
]


def second_half(s):
    """Перший BOS після CHoCH, коли D1 ще не розвернувся: друга частина позиції."""
    armed = False
    for i in range(s.start, s.N):
        e = s.st["ev"][i]
        if e == 2:
            armed = True
        elif e < 0:
            armed = False
        elif e == 1 and armed:
            armed = False
            if s.trend[i] != 1:
                yield from bt.market(s, i, s.st["sl"][i] - bt.BUF * s.atr[i])


def history():
    f = DATA.parent / "docs" / "backtest_results.csv"
    r = pd.read_csv(f)
    return {(x.setup, x.side): x for x in r.itertuples()
            if x.exit == ("mid" if x.setup.startswith("range") else "trail")}


def scan(d4, d1, t0, t1):
    """Сигнали, чия 4h свічка закрилась у (t0, t1]. Лише закриті свічки на вході."""
    lc = d4.close.iloc[-1]
    nxt = d4.index[-1] + H4
    d = pd.concat([d4, pd.DataFrame(dict(open=lc, high=lc, low=lc, close=lc), index=[nxt])])
    reg = map_daily(daily_regime(d1), d.index, H4)
    hist, raw = history(), []
    for sg in (1, -1):
        s = bt.Side(d, reg, np.zeros(len(d)), sg, 5)
        rules = RULES + [("перший BOS після зламу: друга половина", second_half, "РОЗВОРОТ", 1)]
        for name, fn, st, w in rules:
            for e, px, stop, rng in fn(s):
                t = s.idx[e]                         # відкриття бару входу = закриття сигнального
                if px is not None or not t0 - 10 * PAUSE < t <= t1:
                    continue
                tr = int(s.trend[e - 1])
                kind = st or ("ТРЕНД" if tr == 1 else "РОЗВОРОТ")
                raw.append(dict(t=t, sg=sg, kind=kind, w=w, name=name, trend=tr, entry=abs(s.c[e - 1]), stop=abs(stop),
                                tgt=None if rng is None else abs(rng[1]), second=fn is second_half,
                                h=hist.get((fn.__name__, "L" if sg == 1 else "S"))))
    out, last = [], {}
    for t, g in pd.DataFrame(raw).groupby("t") if raw else []:
        for (sg, kind), q in g.groupby(["sg", "kind"]):
            q = q.sort_values("w", ascending=False)
            x = q.iloc[0].to_dict()
            x["name"] = " + ".join(dict.fromkeys(q.name if isinstance(q.name, list) else q["name"]))
            key = (sg, kind, x["second"])
            if key in last and t - last[key] < PAUSE:
                continue
            last[key] = t
            if t > t0:
                out.append(x)
    return out


def text(x):
    side = "ЛОНГ" if x["sg"] == 1 else "ШОРТ"
    d = abs(x["entry"] - x["stop"])
    if x["kind"] == "РОЗВОРОТ":
        part = "друга половина позиції" if x["second"] else "перша половина, другу додати після BOS"
        risk = f"0.25% ({part}; разом до 0.5%)"
    elif x["kind"] == "ФЛЕТ" or x["sg"] == -1:
        risk = "до 0.5%"
    else:
        risk = "до 1%"
    two = x["entry"] + 2 * x["sg"] * d
    tgt = f"середина флету {x['tgt']:,.0f}" if x["tgt"] is not None and x["tgt"] == x["tgt"] else f"2R = {two:,.0f}, далі трейлінг за свінгами"
    h = x["h"]
    st = ("обидві половини разом: +0.30R" if x["sg"] == 1 else "обидві половини разом: -0.07R -> ІСТОРІЯ ПРОТИ") if x["second"] else \
         "немає" if h is None or h != h else f"{h.n} угод, {h.win:.0f}% влучань, {h.avgR:+.2f}R в середньому" + (" -> ІСТОРІЯ ПРОТИ" if h.avgR < 0 else "")
    return (f"{side} | {x['name']} | закриття 4h {x['t']:%d.%m %H:%M} UTC | вхід ~{x['entry']:,.0f}, стоп {x['stop']:,.0f} "
            f"({100 * d / x['entry']:.1f}%), ціль {tgt} | ризик {risk} | історія: {st}")
