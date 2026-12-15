import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"

# Внутри служебных меток и экранированных эмодзи встречаются цифры.
SERVICE = re.compile(r"<[^<>\n]{1,90}>|\\u[0-9a-fA-F]{4}")
NUMBER = r"\d+(?:[ \u00a0\u202f’']\d{3}(?!\d))*(?:[.,]\d+)*"
SCALE = (r"тыс(?:яч(?:а|и|у|ей)?)?|тыщ[аиу]?|миллион(?:а|ов)?|млн|мил|мл|"
         r"лям(?:а|ов)?|косар(?:ь|я|ей)|сотен|сотни|рубл(?:ей|я|ь)|[ткмk]")
CURRENCY = r"руб(?:л(?:ей|я|ь))?|р|доллар(?:а|ов)?|евро|₽|\$|€"
UNIT = rf"(?:{SCALE})(?:\.?[ \xa0]*(?:{CURRENCY})|\.?₽)?|{CURRENCY}"
MONEY = re.compile(
    rf"(?:(?:\d+ *м(?:лн|ил)?|миллион|лям) +(?=\d{{1,3}}\b)|тысяч +(?:за +)?)?"
    rf"{NUMBER}(?:[ \xa0]*(?:{UNIT})(?![а-яёa-z]))?", re.I)
WORDS = re.compile(
    r"\b(?:полмиллиона|миллион|милион|мильон|лям(?:он)?|лимон|сотк[ау]|полтинник|"
    r"тысячу|тыщу|десятку|пят[её]рку|полтора|три|пять|двести|пятьсот|пятьдесят|"
    r"две|два|шесть|один|четыре|семь|восемь|девять|десять|сто|двадцать|тридцать|"
    r"сорок|шестьдесят|семьдесят|восемьдесят|девяносто|триста|четыреста|шестьсот|"
    r"семьсот|восемьсот|девятьсот|тр[её]хсот|[а-яё]+надцать)\b"
    r"(?: +(?:сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|"
    r"девятьсот|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|один|два|три|четыре|пять|шесть|семь|восемь|девять)\b){0,3}"
    rf"(?: +(?:{UNIT})(?![а-яёa-z]))?", re.I
)


@dataclass
class Chat:
    id: str
    vertical: str
    messages: list
    target: str | None


@dataclass
class Candidate:
    chat: int
    pos: int
    start: int
    price: str
    left: str
    right: str
    before: str
    after: str
    value: float


def read_chats(path):
    chats = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            chats.append(Chat(row["chat_id"], row["vertical"], json.loads(row["payload"]),
                              row.get("target")))
    return chats


def training_set(chats):
    seen, conflicts = {}, set()
    for c in chats:
        if c.id in seen and seen[c.id].target != c.target:
            conflicts.add(c.id)
        seen[c.id] = c
    return [c for c in seen.values() if c.id not in conflicts]


def numeric(price):
    match = re.match(NUMBER, price)
    if not match:
        return 0
    digits = re.sub(r"[\s’']", "", match[0]).replace(",", ".")
    if re.fullmatch(r"\d+(?:\.\d{3})+", digits):
        digits = digits.replace(".", "")
    if digits.count(".") > 1 or len(digits) > 15:
        return 0
    suffix = price[match.end():].strip().lower()
    scale = 1_000_000 if suffix.startswith(("м", "лям")) else (
        1000 if suffix.startswith(("т", "к", "k")) else 1)
    return float(digits) * scale


def spans(text):
    masked = SERVICE.sub(lambda m: "#" * len(m[0]), text)
    end = 0
    for m in sorted([*MONEY.finditer(masked), *WORDS.finditer(masked)], key=lambda m: m.start()):
        if m.start() < end:
            continue
        end = m.end()
        if re.search(r"т\. *р$", m[0], re.I) and masked[end:end+1] == ".":
            end += 1
        yield m.start(), end


def clean(text):
    return " ".join(SERVICE.sub(" ", text).lower().replace("ё", "е").split())


def candidates(chats):
    rows = []
    for i, chat in enumerate(chats):
        turns = [("продавец " if m["side"] else "покупатель ") + clean(m["text"])
                 for m in chat.messages]
        for j, msg in enumerate(chat.messages):
            if msg["side"]:
                continue
            text = msg["text"]
            for start, end in spans(text):
                price = text[start:end]
                rows.append(Candidate(i, j, start, price, clean(text[:start])[-240:],
                                      clean(text[end:])[:240], " | ".join(turns[max(0, j-4):j])[-300:],
                                      " | ".join(turns[j+1:j+5])[:300], numeric(price)))
    return rows


MEASUREMENT = re.compile(
    r"^(?:соток|км|час(?:а|ов)?|лет|год[ау]?|метр(?:а|ов)?|см|штук[аи]?|мм|дн(?:я|ей)|"
    r"м²|кг|тонн[аы]?|человек[а]?|минут[ыа]?|месяц(?:а|ев)?)\b"
)
REJECTION = re.compile(r"^не (?:готов[аы]?|буду|смогу|могу) (?:куп|заб|брат|взять)")
REDUCTION = re.compile(r"^(?:уступ\w*|скин\w*|сброс\w*) на\b|^(?:скидк\w*|доплат\w*)\b")


def filter_scores(rows, scores):
    """Исключаем явные единицы измерения, сумму скидки и отказ от покупки."""
    for r, score in zip(rows, scores, strict=True):
        measure = re.fullmatch(NUMBER, r.price) and MEASUREMENT.match(r.right)
        if measure or REJECTION.match(r.right) or REDUCTION.match(r.right):
            yield 0.0
        else:
            yield score


def predict(chats, rows, scores, threshold):
    best = [0.0] * len(chats)
    result = [NONE] * len(chats)
    for row, score in zip(rows, scores, strict=True):
        if score > best[row.chat] and score >= threshold:
            best[row.chat] = score
            result[row.chat] = row.price
    return result


def evaluate(chats, predictions):
    counts = {v: [0, 0, 0] for v in VERTICALS}
    for c, p in zip(chats, predictions, strict=True):
        if c.target is None:
            raise ValueError("Нет разметки")
        n = counts[c.vertical]
        n[0] += p != NONE
        n[1] += c.target != NONE
        n[2] += p == c.target != NONE
    f1 = [2 * correct / (p + t) if p + t else 0.0 for p, t, correct in counts.values()]
    return f1 + [sum(f1) / len(f1)]


def check_answer(chats, path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Неверный заголовок")
        answers = list(reader)
    by_id = {c.id: c for c in chats}
    if len(answers) != len(chats) or len(by_id) != len(chats) or {a[0] for a in answers} != set(by_id):
        raise ValueError("Проверьте число строк и уникальность chat_id")
    for key, price in answers:
        if not price.strip() or price != price.strip() or (price != NONE and not any(
            not m["side"] and price in m["text"] for m in by_id[key].messages
        )):
            raise ValueError(f"Недопустимый фрагмент для {key}")


def write_answer(chats, predictions, path):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((c.id, p) for c, p in zip(chats, predictions, strict=True))
    check_answer(chats, path)
