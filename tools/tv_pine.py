#!/usr/bin/env python3
"""Збирає індикатор TradingView (Pine v6) з розміток агентів tv/<SYM>.json (формат grafik.py) у tv/komanda.pine.

python3 tools/tv_pine.py
Один індикатор на всі ринки: показує розмітку того інструмента, який відкрито. Компіляцію перевіряє сервер TradingView
під час збереження (update_pine_script), локально вона НЕ перевіряється.
"""
import json, re, sys
from pathlib import Path
import pandas as pd
from hvyli import perevirka
TV = Path(__file__).resolve().parent.parent / "tv"
TICK = {"XAU": ["XAU", "GOLD"], "XAG": ["XAG", "SILVER"], "US100": ["US100", "NAS100", "USTEC", "NDX", "NQ"], "BTC": ["BTC", "XBT"]}
HEAD = '''//@version=6
// Згенеровано tools/tv_pine.py. Розмітка агентів, не торгова порада. Ціни: ф'ючерси OKX.
indicator("Команда: хвилі та рівні", shorttitle = "Команда", overlay = true, max_lines_count = 500, max_labels_count = 500, max_boxes_count = 100)
bool showSub = input.bool(true, "Внутрішні хвилі")
bool showMin = input.bool(true, "Найменші хвилі (лише 15m і менше)")
bool showAlt = input.bool(false, "Запасний рахунок")
bool showLev = input.bool(true, "Рівні, цілі та зони")
bool showInf = input.bool(true, "Висновок агента")
color cMain = input.color(color.new(#2962ff, 0), "Основний рахунок")
color cSub = input.color(color.new(#00a888, 0), "Внутрішні хвилі")
color cAlt = input.color(color.new(#ff9800, 0), "Запасний рахунок")
color cLev = input.color(color.new(#787b86, 0), "Рівні")
color cZone = input.color(color.new(#00a888, 80), "Зони")
color cBad = input.color(color.new(#f23645, 0), "Скасування")

bool isLow = timeframe.in_seconds() <= 900
// ламана: "секунди/100,ціна,підпис;..." ; mode 0 усі підписи, 1 без останнього
poly(string s, color c, int w, string st, string sz, int mode) =>
    array<string> a = str.split(s, ";")
    int n = array.size(a)
    for i = 0 to n - 1
        array<string> z = str.split(array.get(a, i), ",")
        int t = int(str.tonumber(array.get(z, 0))) * 100000
        float p = str.tonumber(array.get(z, 1))
        array<string> o = str.split(array.get(a, i == 0 ? 1 : i - 1), ",")
        float po = str.tonumber(array.get(o, 1))
        if i > 0
            line.new(int(str.tonumber(array.get(o, 0))) * 100000, po, t, p, xloc = xloc.bar_time, color = c, width = w, style = st)
        string x = array.get(z, 2)
        if x != "_" and not (mode == 1 and i == n - 1)
            label.new(t, p, str.replace_all(x, "|", "\\n"), xloc = xloc.bar_time, yloc = yloc.price, style = p > po ? label.style_label_down : label.style_label_up, color = color.new(c, 100), textcolor = c, size = sz)
onSym(string x) => str.startswith(syminfo.ticker, x)
level(int t, float p, string s, color c, int w, string st) =>
    int r = time + timeframe.in_seconds() * 1000 * 12
    line.new(t, p, r, p, xloc = xloc.bar_time, color = c, width = w, style = st)
    label.new(r, p, s, xloc = xloc.bar_time, yloc = yloc.price, style = label.style_label_left, color = color.new(c, 100), textcolor = c, size = size.small)
zone(int t, float lo, float hi, string s) =>
    box.new(t, hi, time + timeframe.in_seconds() * 1000 * 12, lo, xloc = xloc.bar_time, border_color = color.new(cZone, 50), bgcolor = cZone, text = s, text_color = chart.fg_color, text_size = size.small, text_halign = text.align_right)
info(string s) =>
    table t = table.new(position.top_right, 1, 1, bgcolor = color.new(chart.bg_color, 20), border_width = 1, border_color = cLev)
    table.cell(t, 0, 0, s, text_color = chart.fg_color, text_size = size.small, text_halign = text.align_left)
'''


def ms(t): return int(pd.Timestamp(t).timestamp() * 1000)
def q(s): return '"' + re.sub(r"\s+", " ", str(s)).replace("\\", "/").replace('"', "'") + '"'


def block(m):
    s, first = m["sym"], ms(min(x["t"] for g in ("main", "alt") for x in m.get(g, [])))
    if (bad := perevirka(m)): raise SystemExit(f"{s}: " + "\n".join(bad))
    o = [f"\n// {s} {m['tf']}", "if barstate.islastconfirmedhistory and (" + " or ".join(f'onSym("{x}")' for x in TICK.get(s, [s])) + ")"]
    mp = {x["p"] for x in m["main"]}; tail = {z[-1]["p"]: z[-1]["x"] for z in m.get("sub", []) if z[-1]["p"] in mp}   # кінець внутрішньої = кінець великої: один підпис
    def poly(P, c, w, st, sz, mode, L):
        assert all(ms(a["t"]) % 100000 == 0 for a in P)
        return f'poly("' + ";".join(f"{ms(a['t']) // 100000},{a['p']:g},{x or '_'}" for a, x in zip(P, L)) + f'", {c}, {w}, {st}, {sz}, {mode})'
    tx = lambda x: q(x)[1:-1].replace(",", ".").replace(";", " ")
    if m.get("sub"): o.append("    if showSub")
    for P in m.get("sub", []): o.append("        " + poly(P, "cSub", 1, "line.style_solid", "size.small", int(P[-1]["p"] in mp), [tx(a["x"]) for a in P]))
    if m.get("dribni"): o.append("    if showMin and isLow")
    for P in m.get("dribni", []): o.append("        " + poly(P, "cAlt", 1, "line.style_dotted", "size.tiny", 1, [""] + list("12345" if len(P) == 6 else "abc")))
    lastC = max([j for j, z in enumerate(m["main"]) if z["x"] == "C"], default=0)
    for g, c, w, st, sz in (("main", "cMain", 2, "line.style_solid", "size.normal"), ("alt", "cAlt", 1, "line.style_dashed", "size.small")):
        P, L = m.get(g, []), []
        if not P: continue
        for i, a in enumerate(P):           # біля ціни дрібний підпис, далі великий, далі вид корекції
            up = a["p"] > (P[i + 1] if i + 1 < len(P) else P[i - 1])["p"]
            e = tail.get(a["p"]) if g == "main" else None; k = m.get("pidpys", {}).get(a["x"]) if g == "main" and i >= lastC else None
            z = [tx(x) for x in (e if e and "йде" not in e else "", a["x"], k) if x] if a["x"] else []
            L.append("|".join(z[::-1] if up else z))
        if g == "alt": o.append("    if showAlt")
        o.append(("        " if g == "alt" else "    ") + poly(P, c, w, st, sz, 0, L))
    o.append("    if showLev"); n = len(o)
    for z in m.get("zones", []): o.append(f"        zone({ms(z['t']) if z.get('t') else first}, {float(z['lo'])}, {float(z['hi'])}, {q(z['x'])})")
    for l in m.get("levels", []): o.append(f"        level({first}, {float(l['p'])}, {q(l['x'])}, cLev, 1, line.style_dotted)")
    for z in m.get("nakl", []):                 # наклонка: дві точки, продовжуємо на 40 свічок уперед
        t1, t2 = ms(z["t1"]), ms(z["t2"]); t3 = t2 + 40 * int(pd.Timedelta(m["tf"]).total_seconds() * 1000); y = z["p2"] + (z["p2"] - z["p1"]) / (t2 - t1) * (t3 - t2)
        o.append(f'        poly("{t1 // 100000},{z["p1"]:g},_;{t3 // 100000},{y:.6g},{tx(z.get("x", "наклонка"))}", cAlt, 2, line.style_solid, size.small, 0)')
    if m.get("invalid"): o.append(f"        level({first}, {float(m['invalid'])}, \"✕ скасування\", cBad, 2, line.style_solid)")
    if len(o) == n: o.pop()
    o.append("    if showInf\n        info(" + q(f"{s} {m['tf']}: {m.get('title', '')}") + ' + "\\nОновлено ' + m.get("upd", "?") + ' (Копенгаген). Навчання, не сигнал")')
    return "\n".join(o)


if __name__ == "__main__":
    M = [json.loads(p.read_text()) for p in sorted(TV.glob("*.json"))]
    code = HEAD + "\n".join(map(block, M)) + "\n"
    (TV / "komanda.pine").write_text(code); print("tv/komanda.pine", len(code), "символів:", ", ".join(m["sym"] for m in M))
