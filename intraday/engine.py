"""Рушій інтрадей-стратегії. Усе причинне: на барі i відомо лише те, що закрилося до кінця бару i.
Лонг рахується на звичайних цінах, шорт тим самим кодом на дзеркальних (від'ємних)."""
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit
DIR = Path(__file__).resolve().parent.parent / "data" / "intraday"
CRYPTO, FUND = ["BTC", "ONDO", "HYPE", "PEPE"], ["XAU", "XAG", "NASDAQ", "EURUSD"]
# витрати на коло, % ціни: біржа (тейкер+прослизання) і брокер (спред) для фонду
COST = dict(BTC=.0011, ONDO=.0014, HYPE=.0013, PEPE=.0014, XAU=.0011, XAG=.0012, NASDAQ=.0012, EURUSD=.00015)
BROKER = dict(XAU=.00015, XAG=.0006, NASDAQ=.0002, EURUSD=.00012)
LOCK = pd.Timestamp("2026-09-01")                         # відкладений тест: з цієї дати
AGG = dict(open="first", high="max", low="min", close="last", volume="sum", tb="sum")

def load(n, tf=5):
    d = pd.read_pickle(DIR / f"{n}.pkl").astype(float)
    return d if tf == 5 else d.resample(f"{tf}min").agg(AGG).dropna()

def ewm(x, a): return pd.Series(x).ewm(alpha=a, adjust=False).mean().to_numpy()

@njit(cache=True)
def pivots(h, l, n):
    N = len(h); ph = np.full(N, -1); pl = np.full(N, -1)   # останній ПІДТВЕРДЖЕНИЙ на барі i
    a = b = -1
    for i in range(2 * n, N):
        p = i - n; okh = okl = True
        for k in range(p - n, i + 1):
            if h[k] > h[p]: okh = False
            if l[k] < l[p]: okl = False
        if okh: a = p
        if okl: b = p
        ph[i], pl[i] = a, b
    return ph, pl

@njit(cache=True)
def sweeps(l, c, L, back):
    """L[i,j]: рівні під ціною. Зняття: мінімум нижче рівня, закриття назад вище нього протягом back барів.
    -> бар повернення/мінімум зняття/які рівні (бітова маска)."""
    N, J = L.shape; at = np.zeros(N, np.int64); low = np.full(N, np.nan)
    first = np.full(J, -1); mn = np.zeros(J); lv = np.full(J, np.nan)
    for i in range(1, N):
        for j in range(J):
            x = L[i, j]
            if first[j] < 0:
                if x == x and l[i] < x and c[i - 1] > x: first[j] = i; mn[j] = l[i]; lv[j] = x
            if first[j] >= 0:
                mn[j] = min(mn[j], l[i])
                if c[i] > lv[j]:
                    at[i] |= 1 << j; low[i] = mn[j] if low[i] != low[i] else min(low[i], mn[j]); first[j] = -1
                elif i - first[j] >= back: first[j] = -1
    return at, low

@njit(cache=True)
def state(o, h, l, c, atr, rsi, ph, pl, swat, swlow):
    """Стан на кожному барі: вік зняття, дивергенція, CHoCH, FVG, відкат."""
    N = len(c)
    age = np.full(N, 9999); mask = np.zeros(N, np.int64); slow = np.full(N, np.nan)
    div = np.zeros(N); choch = np.full(N, 9999)
    ft, fb, fage = np.full(N, np.nan), np.full(N, np.nan), np.full(N, 9999); f3 = np.zeros(N); fsz = np.zeros(N)
    A, M, S = 9999, 0, np.nan; ch = 9999; chlvl = np.nan
    T = B = np.nan; FA = 9999; F3 = 0.; FS = 0.
    for i in range(60, N):
        A += 1; ch += 1; FA += 1
        if swat[i]:
            M = swat[i] | (M if A < 6 else 0); S = swlow[i]; A = 0; ch = 9999
            chlvl = h[ph[i]] if ph[i] >= 0 else np.nan
        elif l[i] < S: S = l[i]; A = 9999                 # зняття скасоване новим мінімумом
        if A < 9999 and ch > 9000 and c[i] > chlvl: ch = 0
        # бичачий FVG: мінімум 3-ї свічки вище максимуму 1-ї
        if l[i] > h[i - 2] and c[i - 1] > o[i - 1] and l[i] - h[i - 2] > .15 * atr[i]:
            T, B, FA = l[i], h[i - 2], 0; FS = (T - B) / atr[i]
            r = max(h[i] - l[i], 1e-12); body = abs(c[i] - o[i])
            F3 = 2. if (h[i] - max(o[i], c[i])) > .5 * r else (3. if body > .8 * atr[i] else 1.)   # відбій / імпульс / пауза
        elif c[i] < B: T = B = np.nan; FA = 9999
        # дивергенція: мінімум останніх 8 барів нижчий за попередній свінг-мінімум, RSI вищий
        k = i
        for q in range(i - 7, i + 1):
            if l[q] < l[k]: k = q
        best = 0.
        for q in range(k - 5, max(k - 60, 3), -1):
            if l[q] <= l[q - 1] and l[q] <= l[q + 1] and l[q] <= l[q - 2] and l[q] <= l[q + 2] and l[q] <= l[q - 3] and l[q] <= l[q + 3]:
                if l[k] < l[q] and rsi[q] < 45: best = max(best, rsi[k] - rsi[q])
                if l[q] < l[k]: break
        div[i] = best
        age[i], mask[i], slow[i], choch[i] = A, M, S, ch
        ft[i], fb[i], fage[i], f3[i], fsz[i] = T, B, FA, F3, FS
    return age, mask, slow, div, choch, ft, fb, fage, f3, fsz

def patterns(o, h, l, c, atr):
    """Бичачі свічкові патерни на закритті бару i -> бітова маска."""
    s = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
    o1, h1, l1, c1, o2, c2, h2 = s(o, 1), s(h, 1), s(l, 1), s(c, 1), s(o, 2), s(c, 2), s(h, 2)
    r, b = np.maximum(h - l, 1e-12), np.abs(c - o); b1, b2 = np.abs(c1 - o1), np.abs(c2 - o2); g = c > o
    eng = g & (c1 < o1) & (c >= o1) & (o <= c1 + .05 * atr) & (b > .5 * atr)
    pin = (np.minimum(o, c) - l > .6 * r) & (h - np.maximum(o, c) < .2 * r) & (r > .8 * atr)
    star = g & (c2 < o2) & (b2 > .6 * atr) & (b1 < .4 * b2) & (c > (o2 + c2) / 2)
    ins = g & (c2 < o2) & (b2 > .5 * atr) & (c1 > o1) & (c1 < o2) & (o1 > c2 - .05 * atr) & (c > o2)
    mar = g & (b > .75 * r) & (b > 1.2 * atr)
    return eng * 1 + pin * 2 + star * 4 + ins * 8 + mar * 16

def htf(d, rule, hrs):
    x = d.close.resample(rule).last().dropna(); e = x.ewm(span=50, adjust=False).mean()
    z = pd.DataFrame({"t": np.sign(x - e) * ((np.sign(x - e) == np.sign(e - e.shift(5)))), "dist": (x - e) / x})
    z.index = z.index + pd.Timedelta(hours=hrs)
    return z

def levels(d, tf):
    """Пули ліквідності (верх, низ): вчорашній день, Азія, Лондон, минулий тиждень, свінг 1h, свінг 4h."""
    bar = pd.Timedelta(minutes=tf); end = d.index + bar; up, dn = [], []
    def add(H, L, known):
        for q, x in ((up, H), (dn, L)):
            y = pd.Series(np.asarray(x, float), index=known).dropna(); y = y[~y.index.duplicated(keep="last")].sort_index()
            q.append(y.reindex(d.index, method="ffill").to_numpy())     # рівень відомий до ВІДКРИТТЯ бару
    D = d.resample("1D").agg(AGG).dropna(); add(D.high, D.low, D.index + pd.Timedelta(days=1))
    for a, b in ((0, 7), (7, 13)):
        q = d[(d.index.hour >= a) & (d.index.hour < b)]; q = q.groupby(q.index.normalize()).agg(AGG); add(q.high, q.low, q.index + pd.Timedelta(hours=b))
    W = d.resample("W-SUN").agg(AGG).dropna(); add(W.high, W.low, W.index + pd.Timedelta(days=1))
    for rule, hr in (("1h", 1), ("4h", 4)):
        x = d.resample(rule).agg(AGG).dropna(); ph, pl = pivots(x.high.to_numpy(), x.low.to_numpy(), 3); k = x.index + pd.Timedelta(hours=hr)
        add(np.where(ph >= 0, x.high.to_numpy()[ph], np.nan), np.where(pl >= 0, x.low.to_numpy()[pl], np.nan), k)
    return np.column_stack(up), np.column_stack(dn)

class Side: pass
def build(n, tf, d=None):
    d = load(n, tf) if d is None else d
    up, dn = levels(d, tf); bar = pd.Timedelta(minutes=tf); out = {}
    H1, H4 = htf(d, "1h", 1), htf(d, "4h", 4); D1 = htf(d, "1D", 24)
    m = lambda z, c: z[c].reindex(d.index + bar, method="ffill").to_numpy()
    for sg in (1, -1):
        s = Side(); s.sg, s.idx, s.n, s.tf = sg, d.index, n, tf
        s.o, s.c = sg * d.open.to_numpy(), sg * d.close.to_numpy()
        s.h, s.l = (d.high.to_numpy(), d.low.to_numpy()) if sg == 1 else (-d.low.to_numpy(), -d.high.to_numpy())
        pc = np.r_[s.c[0], s.c[:-1]]; s.atr = ewm(np.maximum(s.h, pc) - np.minimum(s.l, pc), 1 / 14)
        s.atr = np.maximum(s.atr, 1e-12)
        df = np.diff(s.c, prepend=s.c[0]); u, w = ewm(np.clip(df, 0, None), 1 / 14), ewm(np.clip(-df, 0, None), 1 / 14)
        s.rsi = 100 * u / np.where(u + w == 0, 1, u + w)
        s.ph, s.pl = pivots(s.h, s.l, 3)
        L = dn if sg == 1 else -up; s.L, s.U = L, (up if sg == 1 else -dn)
        at, low = sweeps(s.l, s.c, L, 3)
        (s.age, s.mask, s.slow, s.div, s.choch, s.ft, s.fb, s.fage, s.f3, s.fsz) = state(s.o, s.h, s.l, s.c, s.atr, s.rsi, s.ph, s.pl, at, low)
        s.pat = patterns(s.o, s.h, s.l, s.c, s.atr)
        s.t1, s.t4, s.tD = sg * m(H1, "t"), sg * m(H4, "t"), sg * m(D1, "t"); s.d4 = sg * m(H4, "dist")
        s.hour = (d.index + bar).hour.to_numpy(); s.dow = d.index.dayofweek.to_numpy()
        v = d.volume.to_numpy(); s.vr = v / np.maximum(pd.Series(v).rolling(96).mean().to_numpy(), 1e-12)
        s.dlt = sg * (2 * d.tb.to_numpy() / np.maximum(v, 1e-12) - 1)
        s.atrp = s.atr / np.abs(s.c); s.vol = s.atrp / pd.Series(s.atrp).rolling(int(5 * 1440 / tf)).mean().to_numpy()
        out[sg] = s
    return out

@njit(cache=True)
def simulate(o, h, l, c, e, px, stop, tpR, maxb, cost):
    """e: бар входу; px: ціна (nan = відкриття). -> R чистими, R брудними, бар виходу. Стоп і ціль в одному барі = стоп."""
    n = len(e); R = np.full(n, np.nan); G = np.full(n, np.nan); X = np.zeros(n, np.int64)
    for j in range(n):
        i = e[j]; lim = px[j] == px[j]; p = px[j] if lim else o[i]; r = p - stop[j]
        if r <= 0: continue
        t = p + tpR[j] * r; end = min(i + maxb, len(o) - 1); out = c[end]; x = end
        for k in range(i, end + 1):
            if l[k] <= stop[j]: out = min(stop[j], o[k]) if k > i else stop[j]; x = k; break
            if h[k] >= t and not (lim and k == i): out = t; x = k; break
        G[j] = (out - p) / r; R[j] = G[j] - cost * abs(p) / r; X[j] = x
    return R, G, X
