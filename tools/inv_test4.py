#!/usr/bin/env python3
"""INV, модель 2: чи краще відпрацьовують пробої на монетах, що НЕ корелюють із BTC (5m і 15m, кореляція до 0.7).
Вибірка: випадкові монети з усього архіву Binance USD-M, включно з уже знятими з торгів (щоб не хвалити лише тих, хто вижив). 24 місяці.
Вхід після закриття свічки за рівнем, технічний стоп, витрати 0.15%. python3 tools/inv_test4.py [скільки монет]"""
import re, sys, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np, pandas as pd
from core import DATA
from arhiv5m import one
from inv import inv, oznaky
from tekhnika import syhnaly
from tekhnika_test import AGG
from inv_test2 import ugoda, stat, TF
MS = [str(p) for p in pd.period_range("2024-12", "2026-11", freq="M")]; REF = {}; TFS = ("1h", "4h") if "--nezal" in sys.argv or "--shv" in sys.argv else ("15min", "1h", "4h")          # --shv: перша вибірка без 15m; --nezal: інші монети, ніж у першій вибірці; лише 1h і 4h
NOT = re.compile(r"^(USDC|TUSD|FDUSD|BUSD|USTC|DAI|PAXG|XAUT|XAU|XAG|XPT|XPD|BTCDOM|DEFI|QQQ|SPY|TSLA|NVDA|COIN|MSTR|HOOD|AMZN|PLTR|INTC|CRCL|GOOGL|META|AAPL|EWY|EWJ|MU|SNDK|TSM|EUR|CL|BZ|NATGAS|COPPER)$")


def usi():
    """Усі ...USDT, що колись були в архіві."""
    out, mk = [], ""
    while True:
        u = f"https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=data/futures/um/monthly/klines/&marker={mk}"
        x = urllib.request.urlopen(u, timeout=60).read().decode(); p = re.findall(r"<Prefix>(data/futures/um/monthly/klines/[^<]+/)</Prefix>", x); out += [q.split("/")[-2] for q in p]
        if "<IsTruncated>true" not in x or not p: break
        mk = p[-1]
    return sorted({s[:-4] for s in out if s.endswith("USDT") and s.isascii()} - {s for s in {q[:-4] for q in out} if NOT.match(s)})


def dotyk(h, l, j, px, st):
    """Що раніше, стоп чи 1R / 2R / 3R, до 60 днів. 1 тейк, 0 стоп, nan ще не вирішено. Спірна свічка: стоп."""
    H, L = h[j:j + 17280], l[j:j + 17280]; f = lambda w: int(w.argmax()) if w.any() else 10**9; q = f(L <= st); out = []
    for k in (1, 2, 3):
        x = f(H[1:] >= px + k * (px - st)) + 1; out.append(np.nan if min(x, q) > 10**8 else float(x < q))
    return out


def run(sym):
    try:
        with ThreadPoolExecutor(8) as ex: X = [x for x in ex.map(one, [(sym, m) for m in MS]) if x is not None]
        if not X: return []
        b = pd.concat(X).sort_index(); b = b[~b.index.duplicated()]
        if len(b) < 6000: return []
        rb = REF["BTC"].reindex(b.index).ffill(); k5 = np.log(b.close).diff().rolling(288).corr(np.log(rb).diff())
        c15 = np.log(b.close.resample("15min").last()).diff().rolling(288, min_periods=96).corr(np.log(rb.resample("15min").last()).diff()); c15.index += pd.Timedelta("15min"); k15 = c15.reindex(b.index, method="ffill").to_numpy(); k5 = k5.shift(1).to_numpy()
        ob = (b.close * b.volume).rolling(288).sum().shift(1).to_numpy(); D = b.resample("1D").agg(AGG).dropna(); tr = np.sign(D.close - D.close.ewm(span=50).mean()).shift(1).reindex(b.index, method="ffill").to_numpy()
        B = [b[x].to_numpy() for x in AGG]; V = {1: B, -1: [-B[0], -B[2], -B[1], -B[3]]}; rng = np.random.default_rng(6); rows = []
        for tf in TFS:
            d = b.resample(tf).agg(AGG).dropna()
            if len(d) < 80: continue
            o, h, l, c = (d[x].to_numpy() for x in AGG); pos = np.append(np.searchsorted(b.index.values, d.index.values), len(b)); E, _, a, _ = inv(h, l, c); hor = 60 * TF[tf]
            W = [e for e in E if e["vid"] == "пробій"]; Q = [("рівень", e["i"], e["s"], e["y"], e["n"]) for e in W] + [("закріплення", e["i"] + 1, e["s"], e["y"], e["n"]) for e in W if e["i"] + 1 < len(c) and (c[e["i"] + 1] - e["y"]) * e["s"] > 0] + [("наклонка", i, s, y, n) for i, v, s, y, _, n in syhnaly(h, l, c) if v == "пробиття"]
            for v, i, s, y, n in Q:
                if i < 30 or i > len(d) - 4: continue
                j = pos[i + 1]; O, H, L, C = V[s]
                if j > len(b) - 300 or not np.isfinite(k5[j]) or not np.isfinite(k15[j]): continue
                st = (l if s == 1 else -h)[max(0, i - 5):i + 1].min() - .1 * a[i]; px = O[j]; r = px - st
                if r <= .002 * abs(px) or r > .4 * abs(px): continue
                q = r / abs(px); z = rng.integers(max(300, j - 9000), min(len(b) - 300, j + 9000), 4)
                rows.append((sym, tf, v, s, min(n, 5), k5[j], k15[j], ob[j], j / 288, tr[j] == s, b.index[j], q, *ugoda(O, H, L, C, j, px, st, .0015, hor), *np.mean([ugoda(O, H, L, C, x, O[x], O[x] - q * abs(O[x]), .0015, hor) for x in z], axis=0), *dotyk(H, L, j, px, st)))
        return rows
    except Exception as e: print(sym, repr(e)[:100], flush=True); return []


def zvit():
    """Таблиця з docs/konspekt-inv.md: оборот від 3 млн, 3+ дотики, кореляція до 0.7, за трендом дня. «Нова»: лістинг справді всередині вибірки."""
    from inv_test2 import stat
    for f in ("_inv4.pkl", "_inv4b.pkl"):
        R = pd.read_pickle(DATA / "arh" / f); st = (R.time - pd.to_timedelta(R.dniv, unit="D")).groupby(R.sym).min(); k = R[["k5", "k15"]].max(axis=1); fr = (R.dniv <= 90) & (R.sym.map(st) > pd.Timestamp("2024-12-05"))
        ok = (R.ob >= 3e6) & (R.n >= 3) & (k <= .7) & R.trend.astype(bool) & (R.vid != "наклонка")
        for nm, x in (("нові 1h", R[ok & fr & (R.tf == "1h")]), ("старі 4h", R[ok & ~fr & (R.tf == "4h")])): print(f, nm); print(x.groupby("vid").apply(stat, include_groups=False).to_string())


if __name__ == "__main__":
    if "--zvit" in sys.argv: zvit(); raise SystemExit
    U = usi(); random.seed(7); n = int(sys.argv[1]) if len(sys.argv) > 1 else 160; S = random.sample(U, min(n, len(U))); nz = "--nezal" in sys.argv; S = random.sample(sorted(set(U) - set(S)), n) if nz else S; print("в архіві", len(U), "взято", len(S), flush=True)
    REF["BTC"] = pd.read_pickle(DATA / "arh" / "BTC.pkl").close["2024-11":]
    with Pool(4) as p: R = [r for x in p.imap_unordered(run, S) for r in x]
    R = pd.DataFrame(R, columns="sym tf vid s n k5 k15 ob dniv trend time q R2 R3 R5 b2 b3 b5 w1 w2 w3".split()); R.to_pickle(DATA / "arh" / ("_inv4b.pkl" if nz else "_inv4.pkl")); print(len(R), R.sym.nunique())
