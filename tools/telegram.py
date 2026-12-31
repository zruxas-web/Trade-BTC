#!/usr/bin/env python3
"""Надсилає повідомлення в Telegram-канал.

python3 tools/telegram.py "текст"      # або текст через stdin
python3 tools/telegram.py --find       # показати канали/чати, які бачить бот
python3 tools/telegram.py --wait 100   # чекати до 100 хв на новий допис у каналі й показати його id
Змінні середовища: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (число або @назва публічного каналу).
Біля слів ЛОНГ і ШОРТ (великими) сам ставить 🟢▲ і 🔴▼.
Без TELEGRAM_CHAT_ID береться data/telegram_chat. Токен ніколи не друкується.
"""
import json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from core import ASSET, DATA

API = "https://api.telegram.org"
CHAT = DATA / "telegram_chat"
VAR = "TELEGRAM_CHAT_ID" if ASSET == "btc" else f"TELEGRAM_CHAT_ID_{ASSET.upper()}"   # щоб золото не пішло в канал BTC


def znak(t):
    """🟢▲ ЛОНГ, 🔴▼ ШОРТ. Повторно не додає."""
    for w, z in (("ЛОНГ", "🟢▲"), ("ШОРТ", "🔴▼")):
        t = re.sub(rf"(?<!{z} )\b{w}\b", f"{z} {w}", t)
    return t


def call(method, **kw):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not tok:
        raise SystemExit("НЕ НАЛАШТОВАНО: немає TELEGRAM_BOT_TOKEN")
    try:
        with urllib.request.urlopen(f"{API}/bot{tok}/{method}", urllib.parse.urlencode(kw).encode(), timeout=20) as r:
            return json.load(r)["result"]
    except urllib.error.HTTPError as e:
        try:
            why = json.load(e).get("description", "")
        except ValueError:
            why = ""
        raise SystemExit(f"ПОМИЛКА Telegram {e.code}: {why.replace(tok, '***')}") from None
    except Exception as e:                                  # адреса містить токен: не показуємо traceback
        raise SystemExit(f"ПОМИЛКА зв'язку: {str(e).replace(tok, '***')}") from None


def chats():
    seen = {}
    for u in call("getUpdates", allowed_updates=json.dumps(["message", "channel_post", "my_chat_member"])):
        for v in u.values():
            if isinstance(v, dict) and "chat" in v:
                c = v["chat"]
                seen[c["id"]] = (c["type"], c.get("title") or c.get("first_name", ""))
    return seen


def wait(minutes):
    """Часте опитування: інший читач цього бота (плагін) отримує 409 і відступає."""
    end, err = time.time() + minutes * 60, ""
    while time.time() < end:
        try:
            ch = {k: v for k, v in chats().items() if v[0] == "channel"}
            if ch:
                return ch
        except SystemExit as e:
            if "ПОМИЛКА" not in str(e):
                raise
            err = str(e)
        time.sleep(1.5)
    raise SystemExit(f"Допису в каналі не дочекались. Остання помилка: {err or 'немає'}")


def main():
    if sys.argv[1:2] in (["--find"], ["--wait"]):
        seen = chats() if sys.argv[1] == "--find" else wait(float(sys.argv[2]))
        for k, (t, n) in seen.items():
            print(k, t, n)
        if not seen:
            print("Порожньо: додай бота адміністратором каналу і напиши там будь-що")
        return
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    text = znak(text)
    chat = os.environ.get(VAR, "").strip() or (CHAT.read_text().strip() if CHAT.exists() else "")
    if not text.strip():
        raise SystemExit("Порожній текст")
    if not chat:
        raise SystemExit(f"НЕ НАЛАШТОВАНО: немає {VAR}")
    if ASSET == "xau" and not text.lstrip().startswith("🟡 XAU"):   # канал спільний з BTC: підпис обов'язковий
        text = "🟡 XAU (золото)\n" + text.lstrip()
    call("sendMessage", chat_id=chat, text=text.strip()[:4000], disable_web_page_preview="true")
    print("НАДІСЛАНО")


if __name__ == "__main__":
    main()
