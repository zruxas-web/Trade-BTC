#!/usr/bin/env python3
"""Розмір позиції на ф'ючерсах від ризику.

python3 tools/position.py --deposit 1000 --risk 1 --entry 49900 --stop 48500 --targets 52700,54100
Кілька входів (докупка): --entry 49900,49000 --weights 50,50  -> ризик рахується на ВСЮ позицію.
"""
import argparse
from core import UNIT

a = argparse.ArgumentParser()
a.add_argument("--deposit", type=float, required=True)
a.add_argument("--risk", type=float, default=1, help="%% депозиту на всю угоду")
a.add_argument("--entry", required=True)
a.add_argument("--weights")
a.add_argument("--stop", type=float, required=True)
a.add_argument("--targets", default="")
a.add_argument("--cost", type=float, default=0.07, help="комісія+прослизання, %% на сторону")
a.add_argument("--funding", type=float, default=0.01, help="%% за 8 год")
a.add_argument("--days", type=float, default=5)
a = a.parse_args()

E = [float(x) for x in a.entry.split(",")]
W = [float(x) for x in a.weights.split(",")] if a.weights else [1] * len(E)
if len(W) != len(E) or min(W) <= 0 or a.deposit <= 0 or not 0 < a.risk <= 100:
    raise SystemExit("Помилка у входах, вагах, депозиті або ризику")
W = [w / sum(W) for w in W]
side = 1 if E[0] > a.stop else -1
if any(side * (e - a.stop) <= 0 for e in E):
    raise SystemExit("Усі входи мають бути по один бік від стопа")
avg = sum(w * e for w, e in zip(W, E))
fee = lambda p: (avg + p) * a.cost / 100
loss = side * (avg - a.stop) + fee(a.stop)                 # на 1 одиницю активу
money = a.deposit * a.risk / 100
q = money / loss
lev = q * avg / a.deposit
sd = abs(avg - a.stop) / avg * 100
print(f"{'ЛОНГ' if side == 1 else 'ШОРТ'} | середній вхід {avg:,.1f} | стоп {a.stop:,.1f} ({sd:.2f}%)")
print(f"РОЗМІР {q:.5f} {UNIT} = {q * avg:,.2f} USDT | це {lev:.2f}x від депозиту | втрата на стопі {money:,.2f} ({a.risk:g}%)")
for w, e in zip(W, E):
    if len(E) > 1:
        print(f"  частина {100 * w:.0f}%: {q * w:.5f} {UNIT} по {e:,.1f}")
mx = int(100 / (2 * sd))
print(f"Плече на біржі: не більше {max(1, min(mx, 10))}x ізольована, щоб ліквідація була щонайменше вдвічі далі за стоп")
fd = q * avg * a.funding / 100 * 3 * a.days
print(f"Funding за {a.days:g} дн. при {a.funding}%/8год: ~{fd:.2f} USDT ({fd / money:.2f}R), {'платиш' if side == 1 else 'отримуєш'}, якщо ставка додатна")
for t in [float(x) for x in a.targets.split(",") if x]:
    g = side * (t - avg) - fee(t)
    rr = g / loss
    if rr <= 0:
        print(f"ЦІЛЬ {t:,.0f}: не покриває витрат або з неправильного боку")
    else:
        print(f"ЦІЛЬ {t:,.0f}: +{q * g:,.2f} USDT = {rr:.2f}R | беззбитково, якщо влучань більше {100 / (1 + rr):.0f}%")
if a.risk > 1:
    print("!! Ризик вище за правило 1% на угоду")
