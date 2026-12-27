"""Спільна логіка: індикатори, свінги, структура ринку, режим. Усе причинне:
значення на барі i використовує лише дані до закриття бару i включно."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Актив: змінна ASSET. btc (за замовчуванням) | xau = ф'ючерс XAUUSDT | paxg = токен золота, лише для довгої історії
ASSET = os.environ.get("ASSET", "btc").strip().lower()
NAMES = {"btc": ("BTC", "BTC"), "xau": ("Золото XAUUSDT", "XAU"), "paxg": ("PAXG", "PAXG")}
if ASSET not in NAMES:
    raise SystemExit(f"Невідомий ASSET={ASSET}: btc, xau або paxg")
NAME, UNIT = NAMES[ASSET]
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" if ASSET == "btc" else ROOT / "data" / ASSET
SWING = 5          # фрактал: 5 барів зліва і справа (4h => підтвердження через 20 годин)


def load(tf):
    return pd.read_csv(DATA / f"klines_{tf}.csv.gz", parse_dates=["time"]).set_index("time")


def align(x, ref):
    """Зсуває live-свічки золота до ціни ф'ючерса: на OKX (і в XAUT/USD) база трохи інша, ніж на Binance.
    Зсув = медіана різниці закриттів на останніх спільних свічках. Для BTC нічого не міняє."""
    if ASSET != "xau":
        return x, 0.0
    both = x.index.intersection(ref.index)[-24:]
    if len(both) < 4:
        raise SystemExit("ПОТРІБНО БІЛЬШЕ СВІЧОК: немає спільних з архівом, збільш outputsize (1h: 72, 4h: 24)")
    k = float((ref.close[both] - x.close[both]).median())
    return x + k, k


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def wilder(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    return wilder(np.maximum(h, pc) - np.minimum(l, pc), n)


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.clip(d, 0, None), n), wilder(np.clip(-d, 0, None), n)
    return 100 * up / np.where(up + dn == 0, 1, up + dn)


def adx(h, l, c, n=14):
    up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    a = atr(h, l, c, n)
    pdi = 100 * wilder(np.where((up > dn) & (up > 0), up, 0), n) / np.where(a == 0, 1, a)
    mdi = 100 * wilder(np.where((dn > up) & (dn > 0), dn, 0), n) / np.where(a == 0, 1, a)
    s = pdi + mdi
    return wilder(100 * np.abs(pdi - mdi) / np.where(s == 0, 1, s), n)


def daily_regime(d1):
    """+1 / -1 / 0: ціна відносно EMA50 D1 і нахил EMA50 за 10 днів. Плюс ADX(14) D1."""
    c = d1.close.to_numpy()
    e = ema(c, 50)
    e10 = np.r_[np.full(10, np.nan), e[:-10]]
    t = np.where((c > e) & (e > e10), 1, np.where((c < e) & (e < e10), -1, 0))
    return pd.DataFrame({"trend": t, "adx": adx(d1.high.to_numpy(), d1.low.to_numpy(), c),
                         "ema50": e}, index=d1.index)


def map_daily(reg, idx, bar):
    """Останній ЗАКРИТИЙ день на момент закриття бару (idx = час відкриття бару)."""
    r = reg.copy()
    r.index = r.index + pd.Timedelta(days=1)           # відомо з моменту закриття дня
    return r.reindex(idx + bar, method="ffill").set_axis(idx)


def structure(h, l, c, n=SWING):
    """Останні підтверджені свінги та події структури.
    ev: +1 BOS вгору, +2 CHoCH вгору, -1 BOS вниз, -2 CHoCH вниз."""
    N = len(c)
    sh, sl = np.full(N, np.nan), np.full(N, np.nan)
    shi, sli = np.full(N, -1), np.full(N, -1)
    ev, state = np.zeros(N, int), np.zeros(N, int)
    lvl = np.full(N, np.nan)
    H = L = np.nan
    Hi = Li = -1
    Hb = Lb = True
    s = 0
    for i in range(N):
        p = i - n
        if p >= n:
            if h[p] == h[p - n:i + 1].max():
                H, Hi, Hb = h[p], p, False
            if l[p] == l[p - n:i + 1].min():
                L, Li, Lb = l[p], p, False
        if not Hb and c[i] > H:
            ev[i], lvl[i], Hb = (2 if s == -1 else 1), H, True
            s = 1
        elif not Lb and c[i] < L:
            ev[i], lvl[i], Lb = (-2 if s == 1 else -1), L, True
            s = -1
        sh[i], sl[i], shi[i], sli[i], state[i] = H, L, Hi, Li, s
    return dict(sh=sh, sl=sl, shi=shi, sli=sli, ev=ev, lvl=lvl, state=state)


def unswept(h, l, look=540, n=SWING):
    """Незняті підтверджені свінги за останні look барів: ([(ціна, бар)] вище, [(ціна, бар)] нижче)."""
    N, up, dn = len(h), [], []
    for p in range(max(N - look, n), N - n):
        if h[p] == h[p - n:p + n + 1].max() and h[p + 1:].max() < h[p]:
            up.append((h[p], p))
        if l[p] == l[p - n:p + n + 1].min() and l[p + 1:].min() > l[p]:
            dn.append((l[p], p))
    return sorted(up), sorted(dn, reverse=True)
