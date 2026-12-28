"""Крипто-агент: BTC, ONDO, HYPE, PEPE, модель 1h (h1.py). Надсилає входи з оцінкою >= 0.644 (B) та >= 0.661 (A).
python3 intraday/watch.py            # перевірка останньої закритої години, результат у чат, без Telegram
python3 intraday/watch.py --loop 115 # стежити 115 хв, перевірка після кожного закриття години, сигнали в канал
python3 intraday/watch.py --stats     # вінрейт живих сигналів від START
python3 intraday/watch.py --replay 30 # що було б за 30 днів (модель ці дні бачила: лише для огляду)
"""
import fcntl, json, os, subprocess, sys, time, warnings; warnings.filterwarnings("ignore")
from h1 import *
HERE = Path(__file__).resolve().parent; ST = DIR / "watch_h1.json"; THR, THR_A, MAXC = .644, .661, .12
START, MINN, STOPWR = pd.Timestamp("2026-12-28 01:00"), 50, 62      # живий облік: пауза, якщо за останні 50-100 сигналів WR < 62%
M = joblib.load(MODEL)["M"]; H = pd.Timedelta(hours=1)
NAMES = dict(BTC="BTC/USDT", ONDO="ONDO/USDT", HYPE="HYPE/USDT", PEPE="PEPE/USDT")

def fetch():
    with ThreadPoolExecutor(3) as ex: return dict(zip(AL, ex.map(lambda n: candles(n, 150 if n in CRYPTO else 40), AL)))

def score(D, last):
    br = breadth_of(D); z = [x for x in (cand(n, D, br, last) for n in CRYPTO) if x is not None]
    if not z: return pd.DataFrame(columns=["t", "n", "sg", "p", "stop", "why"])
    z = pd.concat(z); z["p"] = predict(M, z); z = z[z._cs < MAXC]
    return z[["_t", "_n", "_s", "p", "_st", "_why"]].set_axis(["t", "n", "sg", "p", "stop", "why"], axis=1).sort_values(["t", "p"], ascending=[True, False], kind="stable").drop_duplicates(["t", "n"])   # stop у дзеркальних цінах (sg*ціна)

def resolve(d, t, sg, stop):
    """Віртуальна угода по 15m: вхід одразу після закриття години, ціль 0.5R, не довше 3 діб. -> (стан, час виходу)"""
    f = d[d.index >= t + H].iloc[:289]
    if not len(f): return "відкрита", None
    e = sg * f.open.iloc[0]; tp = e + .5 * (e - stop); lo, hi = (f.low, f.high) if sg == 1 else (-f.high, -f.low); lo, hi = lo.to_numpy(), hi.to_numpy()
    if e <= stop: return "без входу", f.index[0]
    for k in range(len(f)):
        if lo[k] <= stop: return "мінус", f.index[k]
        if hi[k] >= tp: return "плюс", f.index[k]
    return ("плюс" if sg * f.close.iloc[-1] > e else "мінус", f.index[-1]) if len(f) == 289 else ("відкрита", None)

def text(r):
    t = (r.t + H).tz_localize("UTC").tz_convert("Europe/Copenhagen")
    return (f"⚡️ ІНТРАДЕЙ · КРИПТО\n\n📊 Інструмент: {NAMES[r.n]}\n⏱ Таймфрейм: 1h\n{'🟢 Напрям: LONG ⬆️' if r.sg == 1 else '🔴 Напрям: SHORT ⬇️'}\n"
            f"⭐️ Якість: {'A (найвища)' if r.p >= THR_A else 'B (хороша)'}\n\n🔎 Підстави: {r.why or 'імпульс і положення ціни'}\n🕒 {t:%d.%m %H:%M}")

def pick(c, D, state):
    """одна угода на інструмент одночасно, як у перевірці"""
    out = []
    for r in c[c.p >= THR].itertuples():
        o = state.get(r.n)
        if o:
            _, end = resolve(D[r.n], pd.Timestamp(o["t"]), o["sg"], o["stop"])
            if end is None or r.t + H <= end: continue
        state[r.n] = {"t": str(r.t), "sg": int(r.sg), "stop": float(r.stop)}; out.append(r)
    return out

def stats():
    """Живий вінрейт: ті самі сигнали, перераховані зі свічок OKX (модель цих даних не бачила). Файл журналу не потрібен."""
    D = fetch(); k = max(int((pd.Timestamp.now("UTC").tz_localize(None) - START) / H) + 1, 1); c = score(D, k); got = pick(c[c.t + H >= START], D, {})
    w = [(r, resolve(D[r.n], r.t, r.sg, r.stop)[0]) for r in got]; z = [x == "плюс" for _, x in w if x in ("плюс", "мінус")][-100:]; wr = 100 * sum(z) / len(z) if z else 0
    print(f"ОБЛІК від {START:%d.%m.%Y}: сигналів {len(w)}, закрито (останні 100) {len(z)}, вінрейт {wr:.0f}%", flush=True)
    return w, len(z) >= MINN and wr < STOPWR

def once(send):
    now = pd.Timestamp.now("UTC").tz_localize(None); D = fetch(); bar = now.floor("60min") - H; need = bar + pd.Timedelta(minutes=45)
    late = [n for n in AL if D[n].index[-1] < need]
    if late: raise RuntimeError(f"немає останнього бару: {late}")
    c = score({n: d[d.index <= need] for n, d in D.items()}, 1); state = json.loads(ST.read_text()) if ST.exists() else {}; got = pick(c, D, state)
    if send and got: ST.write_text(json.dumps(state))                      # спершу стан: краще пропустити, ніж надіслати двічі
    for r in got:
        print("СИГНАЛ", r.n, r.t, f"оцінка {r.p:.3f}\n" + text(r), flush=True)
        if send:
            z = subprocess.run([sys.executable, str(HERE.parent / "tools" / "telegram.py")], input=text(r), text=True, capture_output=True, env={**os.environ, "ASSET": "btc"}); print((z.stdout + z.stderr).strip(), flush=True)
    if not got: print(f"{bar} ТИХО, найкраща оцінка {c.p.max() if len(c) else 0:.3f}", flush=True)

if __name__ == "__main__":
    if "--replay" in sys.argv:
        k = int(sys.argv[-1]); D = fetch(); got = pick(score(D, k * 24), D, {}); w = [resolve(D[r.n], r.t, r.sg, r.stop)[0] for r in got]
        for r, x in zip(got, w): print(r.t, r.n, "LONG" if r.sg == 1 else "SHORT", f"{r.p:.3f}", x, "|", r.why)
        print("сигналів", len(w), "плюс", w.count("плюс"), "мінус", w.count("мінус"))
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
            b = int(time.time() // 3600)
            if b != done and 8 <= time.time() % 3600 < 1800:
                try: once(True); done = b
                except (RuntimeError, OSError, subprocess.SubprocessError) as e: print("ЗБІЙ:", e, flush=True); time.sleep(20)
            time.sleep(3)
        print("КІНЕЦЬ ЗМІНИ")
    else: once(False)
