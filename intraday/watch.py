"""Крипто-агент інтрадей: BTC, ONDO, HYPE, PEPE, 15m. Надсилає в Telegram лише входи з оцінкою моделі >= 0.708 (B), >= 0.741 (A).
python3 intraday/watch.py            # одна перевірка останнього закритого бару, результат у чат, без Telegram
python3 intraday/watch.py --loop 115 # стежити 115 хв, перевірка після кожного закриття 15m, сигнали в канал
python3 intraday/watch.py --stats     # вінрейт живих сигналів від START
python3 intraday/watch.py --replay 30 # що було б за 30 днів, без Telegram
"""
import fcntl, json, os, subprocess, sys, time, warnings; warnings.filterwarnings("ignore")
import joblib
from r3 import *
from okx import candles
HERE = Path(__file__).resolve().parent; ST = DIR / "watch_state.json"; THR, THR_P, MAXC = .708, .741, .06
START, MINN, STOPWR = pd.Timestamp("2026-12-27 21:00"), 50, 62      # живий облік: пауза, якщо за останні 50-100 сигналів WR < 62%
B = joblib.load(HERE / "model.pkl")
NAMES = dict(BTC="BTC/USDT", ONDO="ONDO/USDT", HYPE="HYPE/USDT", PEPE="PEPE/USDT")

def score(D, last):
    """Усі кандидати за останні last барів: ті самі ознаки й фільтри, що в r5.job5, але без майбутніх барів."""
    q0 = build("BTC", 15, D["BTC"])[1]; sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]; out = []
    ref = {f"r{k}": (q0.c - sh(q0.c, k)) / q0.atr / k ** .5 for k in KS} | {"t4": q0.t4, "dl4": np.zeros(len(q0.c)), "_i": q0.idx}
    for n in CRYPTO:
        for sg, s in build(n, 15, D[n]).items():
            N = len(s.c); i = np.arange(N); ev = (s.age <= 2) | (s.div > 3) | (s.pat > 0) | (s.choch == 0) | ((s.fage > 1) & (s.fage < 40) & (s.l <= s.ft))
            ma = pd.Series(s.rsi).rolling(14).mean().to_numpy(); x = (s.rsi > ma) & (sh(s.rsi, 1) <= sh(ma, 1)) & (pd.Series(s.rsi).rolling(20).min().to_numpy() <= 30)
            rx = (pd.Series(x.astype(float)).rolling(4).max().to_numpy() > 0) & (s.rsi > ma)          # ідея користувача: вихід із зони + перетин жовтої лінії
            q = np.flatnonzero(ev & (i >= N - last)); lowk = pd.Series(s.l).rolling(12).min().to_numpy()
            st = np.minimum(lowk[q] - .15 * s.atr[q], s.c[q] - 4 * s.atr[q]); px = s.c[q] - .5 * s.atr[q]; rk = (px - st) / np.abs(px)
            ok = (s.c[q] - st < 9 * s.atr[q]) & (MK[n][1] / rk < MAXC); q, st = q[ok], st[ok]
            if not len(q): continue
            X = feats(s, ref).iloc[q][B["cols"]].to_numpy("float32"); p = sum(m.predict_proba(X)[:, 1] for m in B["models"]) / len(B["models"])
            why = [", ".join(w for w, f in (("RSI перетнув жовту лінію після " + ("перепроданості" if sg == 1 else "перекупленості"), rx[j]), ("зняття ліквідності", s.age[j] < 20), ("дивергенція RSI", s.div[j] > 3), ("свічковий патерн", s.pat[j] > 0), ("злам структури (CHoCH)", s.choch[j] < 20),
                   ("ціна у зоні FVG", s.fage[j] < 40 and s.l[j] <= s.ft[j]), ("за трендом H4", s.t4[j] > 0)) if f) for j in q]
            out.append(pd.DataFrame({"t": s.idx[q], "n": n, "sg": sg, "p": p, "stop": sg * st, "close": sg * s.c[q], "why": why}))
    return pd.concat(out).sort_values("t", kind="stable") if out else pd.DataFrame(columns=["t", "n", "sg", "p", "stop", "close", "why"])

def resolve(d, t, sg, stop):
    """Віртуальна угода: вхід відкриттям наступного бару, ціль 0.5R, не довше 24 год. -> (стан, бар виходу)"""
    f = d[d.index > t].iloc[:97]
    if not len(f): return "відкрита", None
    e = sg * f.open.iloc[0]; s = sg * stop; tp = e + .5 * (e - s); lo, hi = (f.low, f.high) if sg == 1 else (-f.high, -f.low)
    if e <= s: return "без входу", f.index[0]
    for k in range(len(f)):
        if lo.iloc[k] <= s: return "мінус", f.index[k]
        if hi.iloc[k] >= tp: return "плюс", f.index[k]
    return ("плюс" if sg * f.close.iloc[-1] > e else "мінус", f.index[-1]) if len(f) == 97 else ("відкрита", None)

def text(r):
    t = (r.t + pd.Timedelta(minutes=15)).tz_localize("UTC").tz_convert("Europe/Copenhagen"); a = r.p >= THR_P
    return (f"⚡️ ІНТРАДЕЙ · КРИПТО\n\n📊 Інструмент: {NAMES[r.n]}\n⏱ Таймфрейм: 15m\n{'🟢 Напрям: LONG ⬆️' if r.sg == 1 else '🔴 Напрям: SHORT ⬇️'}\n"
            f"⭐️ Якість: {'A (найвища)' if a else 'B (хороша)'}\n\n🔎 Підстави: {r.why or 'імпульс і положення ціни'}\n🕒 {t:%d.%m %H:%M}")

def pick(c, D, state):
    """одна угода на інструмент одночасно, як у перевірці"""
    out = []
    for r in c[c.p >= THR].itertuples():
        o = state.get(r.n)
        if o:
            _, end = resolve(D[r.n], pd.Timestamp(o["t"]), o["sg"], o["stop"])
            if end is None or r.t < end: continue
        state[r.n] = {"t": str(r.t), "sg": int(r.sg), "stop": float(r.stop)}; out.append(r)
    return out

def stats():
    """Живий вінрейт: ті самі сигнали, перераховані зі свічок OKX (модель цих даних не бачила). Файл журналу не потрібен."""
    D = {n: candles(n) for n in CRYPTO}; k = int((pd.Timestamp.now("UTC").tz_localize(None) - START) / pd.Timedelta(minutes=15)) + 1
    c = score(D, max(k, 1)); c = c[c.t >= START].sort_values(["t", "p"], ascending=[True, False]).drop_duplicates(["t", "n"]); got = pick(c, D, {})
    w = [(r, resolve(D[r.n], r.t, r.sg, r.stop)[0]) for r in got]; z = [x == "плюс" for _, x in w if x in ("плюс", "мінус")][-100:]; wr = 100 * sum(z) / len(z) if z else 0
    print(f"ОБЛІК від {START:%d.%m.%Y}: сигналів {len(w)}, закрито (останні 100) {len(z)}, вінрейт {wr:.0f}%", flush=True)
    return w, len(z) >= MINN and wr < STOPWR

def once(send):
    now = pd.Timestamp.now("UTC").tz_localize(None); D = {n: candles(n) for n in CRYPTO}; bar = now.floor("15min") - pd.Timedelta(minutes=15)
    late = [n for n in CRYPTO if D[n].index[-1] < bar]
    if late: raise RuntimeError(f"немає останнього бару: {late}")
    c = score({n: d[d.index <= bar] for n, d in D.items()}, 1); state = json.loads(ST.read_text()) if ST.exists() else {}
    best = c.sort_values("p", ascending=False).drop_duplicates("n") if len(c) else c; got = pick(best, D, state)
    if send and got: ST.write_text(json.dumps(state))                      # спершу стан: краще пропустити, ніж надіслати двічі
    for r in got:
        print("СИГНАЛ", r.n, r.t, f"оцінка {r.p:.3f}\n" + text(r), flush=True)
        if send:
            z = subprocess.run([sys.executable, str(HERE.parent / "tools" / "telegram.py")], input=text(r), text=True, capture_output=True, env={**os.environ, "ASSET": "btc"}); print((z.stdout + z.stderr).strip(), flush=True)
    if not got: print(f"{bar} ТИХО, найкраща оцінка {c.p.max() if len(c) else 0:.3f}", flush=True)

if __name__ == "__main__":
    if "--replay" in sys.argv:
        k = int(sys.argv[-1]); D = {n: candles(n, max(270, k + 130)) for n in CRYPTO}; got = pick(score(D, k * 96), D, {})
        for r in got: print(r.t, r.n, "LONG" if r.sg == 1 else "SHORT", f"{r.p:.3f}", resolve(D[r.n], r.t, r.sg, r.stop)[0], "|", r.why)
        w = [resolve(D[r.n], r.t, r.sg, r.stop)[0] for r in got]; print("сигналів", len(w), "плюс", w.count("плюс"), "мінус", w.count("мінус"))
    elif "--stats" in sys.argv:
        for r, x in stats()[0]: print(r.t, r.n, "LONG" if r.sg == 1 else "SHORT", f"{r.p:.3f}", x)
    elif "--loop" in sys.argv:
        lk = open(DIR / "watch.lock", "w")
        try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: print("ВЖЕ ПРАЦЮЄ"); sys.exit()
        try: bad = stats()[1]
        except (RuntimeError, OSError) as e: print("ЗБІЙ обліку:", e, flush=True); bad = False
        if bad: print("ПАУЗА: вінрейт нижче 62%, сигнали не надсилаються, стратегію треба доопрацювати"); sys.exit()
        end = time.time() + 60 * float(sys.argv[-1]); done = None
        while time.time() < end:
            b = int(time.time() // 900)
            if b != done and 8 <= time.time() % 900 < 600:
                try: once(True); done = b
                except (RuntimeError, OSError, subprocess.SubprocessError) as e: print("ЗБІЙ:", e, flush=True); time.sleep(20)
            time.sleep(3)
        print("КІНЕЦЬ ЗМІНИ")
    else: once(False)
