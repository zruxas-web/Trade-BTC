#!/usr/bin/env python3
"""Погодинний монітор (BTC, або золото з ASSET=xau). Друкує ТИХО або список подій, які сталися після минулої перевірки.

python3 tools/monitor.py <<'X'
<рядки 1h свічок з Twelve Data: datetime;open;high;low;close (UTC)>
X
python3 tools/monitor.py --replay 90     # скільки сигналів було б за останні 90 днів

Події: ціна вперше за 24 год підійшла до рівня; зняття ліквідності; BOS/CHoCH 4h;
зміна режиму D1; різкий рух. Це привід подивитися, а не команда входити.
"""
import argparse, contextlib, io, json, sys
import numpy as np
import pandas as pd
import fetch_data
from core import ASSET, DATA, NAME, align, load, ema, atr, daily_regime, structure, unswept

H, H4, D = pd.Timedelta(hours=1), pd.Timedelta(hours=4), pd.Timedelta(days=1)
LIVE, STATE = DATA / "live_1h.csv", DATA / "monitor_state.json"
AGG = dict(open="first", high="max", low="min", close="last")
NEAR = 0.25            # зона рівня, ATR(4h)
SHOCK = 1.5 if ASSET == "btc" else 2.5   # різкий рух за годину, ATR(4h); золото часто стрибає на новинах США


def agg(h1, rule, n):
    g = h1.resample(rule)
    return g.agg(AGG)[g.close.count() == n]


def levels(d4, d1, a):
    """Рівні за закритими даними; близькі (< 0.5 ATR) зливаються в одну зону."""
    up, dn = unswept(d4.high.to_numpy(), d4.low.to_numpy())
    q = [(v, "незнятий максимум 4h", 1) for v, _ in up] + [(v, "незнятий мінімум 4h", -1) for v, _ in dn]
    px = d4.close.iloc[-1]
    wk, mo = d1.resample("W-SUN").agg(AGG), d1.resample("ME").agg(AGG)
    last = d1.index[-1] + D                                        # поточний день
    wk, mo = wk[wk.index < last], mo[mo.index < last]
    for f, nm in ((wk, "минулого тижня"), (mo, "минулого місяця")):
        if len(f):
            q += [(f.high.iloc[-1], f"максимум {nm}", 1), (f.low.iloc[-1], f"мінімум {nm}", -1)]
    e = ema(d1.close.to_numpy(), 50)[-1]
    q.append((e, "EMA50 D1", 1 if e > px else -1))
    out = []
    for sg in (1, -1):
        grp = []
        for v, nm, s in sorted((x for x in q if x[2] == sg and sg * (x[0] - px) > 0), key=lambda x: sg * x[0]):
            if grp and abs(v - grp[-1][0]) < .5 * a:
                grp[-1][1].append((v, nm))
            else:
                grp.append([v, [(v, nm)]])
        out += [(sg, g[1]) for g in grp]
    return out


def check(h1, d4, d1, t0, t1):
    """Події в (t0, t1]. Усі ряди містять лише свічки, закриті до t1."""
    ev = []
    new = h1[h1.index + H > t0]
    if new.empty:
        return ev
    s = new.index[0]
    p4, p1 = d4[d4.index + H4 <= s], d1[d1.index + D <= s]         # знали до початку вікна
    a = atr(*(p4[k].to_numpy() for k in ("high", "low", "close")))
    a = max(a[-1], np.median(a[-84:])) if ASSET == "xau" else a[-1]   # вихідні: ринок золота спить, ATR оманливо малий
    hi, lo, px = new.high.max(), new.low.min(), new.close.iloc[-1]
    old = h1[(h1.index < s) & (h1.index >= s - D)]
    for sg, zone in levels(p4, p1, a):
        v = zone[0][0]
        edge = v - sg * NEAR * a
        hit = hi >= edge if sg == 1 else lo <= edge
        was = (old.high.max() >= edge if sg == 1 else old.low.min() <= edge) if len(old) else False
        if hit and not was:
            far = zone[-1][0]
            side = "опір" if sg == 1 else "підтримка"
            thru = hi > far if sg == 1 else lo < far
            back = px < v if sg == 1 else px > v
            st = "зайшли за рівень і повернулися" if thru and back else "пробили рівень" if thru else "підійшли до рівня"
            nm = ", ".join(f"{n} {x:,.0f}" for x, n in zone[:4])
            ev.append(("РІВЕНЬ", f"{st}: {side} [{nm}]. Зараз {px:,.0f}"))
    c4 = d4[d4.index + H4 > t0]
    if len(c4):
        z = structure(*(d4[k].to_numpy() for k in ("high", "low", "close")))
        nm = {1: "BOS вгору", -1: "BOS вниз", 2: "CHoCH вгору (можливий розворот)", -2: "CHoCH вниз (можливий розворот)"}
        for i in range(len(d4) - len(c4), len(d4)):
            if z["ev"][i]:
                ev.append(("СТРУКТУРА", f"{nm[z['ev'][i]]}: 4h закрилась {d4.close.iloc[i]:,.0f} за рівнем {z['lvl'][i]:,.0f}"))
            for sg, L, x, c, j in ((1, z["sl"][i], d4.low, d4.close.iloc[i], z["sli"][i]),
                                   (-1, z["sh"][i], d4.high, d4.close.iloc[i], z["shi"][i])):
                if j >= 0 and sg * (x.iloc[i] - L) < 0 < sg * (c - L) and (sg * (x.iloc[j + 1:i] - L) >= 0).all():
                    ev.append(("ЛІКВІДНІСТЬ", f"знято {'мінімум' if sg == 1 else 'максимум'} {L:,.0f} і 4h закрилась назад на {c:,.0f}: "
                                              f"можливий рух {'вгору' if sg == 1 else 'вниз'}"))
    if (d1.index[-1] + D) > t0:
        r = daily_regime(d1).trend
        if r.iloc[-1] != r.iloc[-2]:
            w = {1: "висхідний", 0: "перехідний", -1: "низхідний"}
            ev.append(("ТРЕНД D1", f"режим змінився: {w[int(r.iloc[-2])]} -> {w[int(r.iloc[-1])]}"))
    for t, b in new.iterrows():
        if b.high - b.low >= SHOCK * a:
            ev.append(("РІЗКИЙ РУХ", f"{t:%H:%M} UTC: {100 * (b.close / b.open - 1):+.1f}% за годину, {b.low:,.0f} - {b.high:,.0f}"))
    return ev


def frames(h1, d4, d1, t1):
    cut = lambda f, w, n: f[f.index + w <= t1].iloc[-n:]
    return cut(h1, H, 400), cut(d4, H4, 1500), cut(d1, D, 500)


def refresh():
    """Докачати архів, якщо немає вчорашнього дня (не частіше ніж раз на 3 години)."""
    now = pd.Timestamp.now("UTC").tz_localize(None)
    f, st = DATA / "klines_1h.csv.gz", DATA / "last_fetch"
    if f.exists() and load("1h").index[-1] >= now.normalize() - H:
        return
    if f.exists() and st.exists() and now - pd.Timestamp(st.read_text()) < 3 * H:
        return
    with contextlib.redirect_stdout(io.StringIO()):
        fetch_data.main()
    st.write_text(str(now))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--replay", type=int)
    a = a.parse_args()
    cols = list(AGG)
    refresh()
    h1 = load("1h")[cols]
    if a.replay:
        d4, d1 = load("4h")[cols], load("1d")[cols]
        T, rows = h1.index[-1] + H, []
        for t in pd.date_range(T - a.replay * D, T, freq="1h"):
            for k, m in check(*frames(h1, d4, d1, t), t - H, t):
                rows.append((t, k, m))
        r = pd.DataFrame(rows, columns=["t", "k", "m"])
        print(r.k.value_counts().to_string())
        n = r.groupby("t").size()
        print(f"повідомлень {len(n)} за {a.replay} дн. = {len(n) / a.replay:.1f}/день; тихих днів {a.replay - n.index.normalize().nunique()}")
        print(r.tail(25).to_string(index=False, header=False))
        return
    now = pd.Timestamp.now("UTC").tz_localize(None)
    rows = [x.strip() for x in sys.stdin if x.strip()[:2] == "20"]
    if not rows:
        raise SystemExit("Немає свічок на вході")
    x = pd.read_csv(io.StringIO("\n".join(rows)), sep=";", names=["time"] + cols, parse_dates=["time"]).set_index("time")
    x, base = align(x.sort_index(), h1)
    price, pt = x.close.iloc[-1], x.index.max()
    if now - pt > 2 * H:
        raise SystemExit(f"ПОМИЛКА: дані застарілі, остання свічка {pt} UTC")
    if LIVE.exists():
        x = pd.concat([pd.read_csv(LIVE, parse_dates=["time"]).set_index("time"), x])
    x = x[~x.index.duplicated(keep="last")].sort_index()
    x = x[(x.index > h1.index[-1]) & (x.index + H <= now)]         # лише закриті
    h1 = pd.concat([h1, x])
    miss = pd.date_range(h1.index[0], now.floor("h") - H, freq="1h").difference(h1.index)
    if len(miss):
        raise SystemExit(f"ПОТРІБНО БІЛЬШЕ СВІЧОК: повтори запит 1h з outputsize={int((now - miss[0]) / H) + 2}")
    x.to_csv(LIVE)
    d4, d1 = agg(h1.iloc[-8000:], "4h", 4), agg(h1, "1D", 24)
    t1 = h1.index[-1] + H
    t0 = pd.Timestamp(json.loads(STATE.read_text())["t"]) if STATE.exists() else t1 - H
    t0 = max(t0, t1 - 24 * H)
    ev = check(*frames(h1, d4, d1, t1), t0, t1) if t1 > t0 else []
    STATE.write_text(json.dumps({"t": str(t1)}))
    r = daily_regime(d1).trend.iloc[-1]
    print(f"{NAME} {price:,.0f} | D1 {({1: 'вгору', 0: 'перехідний', -1: 'вниз'})[int(r)]} | перевірено {t0} -> {t1} UTC" + (f" | зсув бази {base:+.1f}" if base else ""))
    if not ev:
        print("ТИХО")
    for k, m in ev:
        print(f"СИГНАЛ {k}: {m}")


if __name__ == "__main__":
    main()
