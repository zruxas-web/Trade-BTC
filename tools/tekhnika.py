#!/usr/bin/env python3
"""Технічний аналіз без хвиль: наклонка (лінія тренду), рівні з кількох дотиків. Усе причинне.

Наклонка: два підтверджені низи, другий вищий (для шорту дзеркально), між ними і після них жодного закриття за лінією.
Сигнал: ДОТИК (третя зустріч, свічка закрилась по свій бік) або ПРОБИТТЯ (закриття за лінією на 0.25 ATR).
Рівень: 2+ повороти в межах 0.35 ATR за останні 400 свічок. Сигнал: ДОТИК, коли ціна прийшла і втрималась.
Стоп: за край свічки і лінії + 0.5 ATR.
"""
import numpy as np
from core import atr
from hvyli import zigzag
K, TOL, BRK, LOOK = 3, .2, .25, 400


def syhnaly(h, l, c, k=K, vid=0, stan=False, sproby=False):
    """[(бар, 'наклонка'|'пробиття'|'рівень', сторона, ціна лінії, стоп, дотиків)]. stan=True: ще й поточні лінії та рівні."""
    a = atr(h, l, c); P, _ = zigzag(h, l, a, k); N, out, now = len(c), [], []
    for s in (1, -1):
        H, L, C = (h, l, c) if s == 1 else (-l, -h, -c)
        lows = [(p[0], p[1] * s, p[3]) for p in P if p[2] * s < 0]; allp = [(p[0], p[1] * s, p[3]) for p in P]
        for j in range(1, len(lows)):                                      # наклонка через два сусідні низи
            (i1, y1, _), (i2, y2, t) = lows[j - 1], lows[j]
            if y2 <= y1 or i2 - i1 < 8: continue
            m = (y2 - y1) / (i2 - i1); line = lambda i: y1 + m * (i - i1); x = np.arange(i1, t + 1)
            if (C[i1:t + 1] < line(x)).any() or t >= N: continue
            n, far, end = 2, True, min(N, t + LOOK)
            for i in range(t + 1, end):
                y = line(i)
                if sproby and L[i] <= y - .05 * a[i - 1] and C[i - 1] > line(i - 1) and L[i - 1] > line(i - 1) - .05 * a[i - 1]: out.append((i, "спроба", -s, y * s, 0., n))
                if C[i] < y - BRK * a[i]: out.append((i, "пробиття", -s, y * s, s * (max(H[max(i2, i - 5):i + 1].max(), y) + .5 * a[i]), n)); break
                if L[i] <= y + TOL * a[i] and C[i] > y:
                    if far: n += 1; out.append((i, "наклонка", s, y * s, s * (min(L[i], y) - .5 * a[i]), n)); far = False
                elif L[i] > y + 1.5 * a[i]: far = True
            else:
                if stan and end == N: now.append(("наклонка", s, line(N - 1) * s, n, i1, i2))
        q = 0; act = []                                                      # рівні: підтримка з поворотів обох видів
        far = {}
        for i in range(1, N):
            while q < len(allp) and allp[q][2] <= i:
                b, y, _ = allp[q]; q += 1
                for g in act:
                    if abs(g[0] - y) < .35 * a[i]: g[0] = (g[0] * g[1] + y) / (g[1] + 1); g[1] += 1; g[2] = b; break
                else: act.append([y, 1, b, True])
                act = [g for g in act if i - g[2] < LOOK]
            for g in act:
                y = g[0]
                if L[i] > y + 1.5 * a[i]: g[3] = True
                elif g[1] >= 2 and g[3] and L[i] <= y + TOL * a[i]:
                    if C[i] > y: out.append((i, "рівень", s, y * s, s * (min(L[i], y) - .5 * a[i]), g[1]))
                    g[3] = False
        if stan: now += [("рівень", s, g[0] * s, g[1], g[2], g[2]) for g in act if g[1] >= 2 and g[0] < C[-1]]
    return (sorted(out), now, a) if stan else sorted(out)
