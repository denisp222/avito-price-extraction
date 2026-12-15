import re
from collections import defaultdict

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from prices import VERTICALS

OFFER = r"заб[еи]|возьм|куп[ил]|готов|предл|отда|отд[аёе]|сдад|уступ|бюдж|рассчит|рассмат|соглас|максим|потолок|потян|возм|интересно|реально|продад|смож|крайн|дава|договор|могу|могли|выкуп|запла[чт]|дорог|торг|предлож|отпуст|отдад"
OTHER = r"скидк|скин|доплат|обмен|сброс|доставк|стоит|стоимост|сколько|размер|длина|высот|ширин|пробег|километр|фото|предоплат"
MEASURE = r"^(?:см|мм|м2|км|шт|кг|час|лет|год|дн|сут|чел|метр|соток|кв|минут|тонн|янв|фев|марта|апр|мая|июн|июл|авг|сент|окт|нояб|дек|%|:|/)"
REPLY = r"нет|не |мало|дешев|миним|низк|смешно|дорог|спасибо|хорош|соглас|пока|отдам|извин|увы|уступ|цена|готов|продам|торг|👎"
BUDGET = (r"бюдж|потолок|максим|рассчит|расчит|рассчет|расчет|предел|ориентир|"
          r"найти|уложи|не (?:боль|выш|дороже)|до [#]|край|предлага|предложить|"
          r"в район|могу дать|готов|на руках|располага|есть всего|денег|сумм|планир")
DISCOUNT = r"скин|скидк|сброс|уступ.{0,6}на |на .{0,7}уступ|доплат|подвин|сниз|минус|рассроч"
ASK = r"сколько|какой бюджет|сумм|цен[ауе]|рассчит|предлага|предлож|рассматрив|готовы|устроит"


def context(r):
    return re.sub(r"\d+", "0", f"{r.left[-65:]} ЦЕНА {r.right[:65]}")


def features(chats, rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.chat].append(r)
    result = []
    for r in rows:
        c = chats[r.chat]
        group = groups[r.chat]
        left, right, price = r.left, r.right, r.price.lower()
        sentence = left + " # " + right
        digits = re.sub(r"\D", "", price)
        prev = r.before.split("|")[-1]
        reply = r.after.split("|")[0]
        same = [x for x in group if x.pos == r.pos]
        original = c.messages[r.pos]["text"].lower()
        at = r.start
        def has(regex, s):
            return bool(re.search(regex, s))
        result.append([
            *(c.vertical == v for v in VERTICALS),
            len(group), len(same), len(c.messages), r.pos, len(c.messages)-r.pos,
            group[0] is r, group[-1] is r, same[-1] is r,
            r.value == max(x.value for x in group), r.value == max(x.value for x in same),
            sum(x.price == r.price for x in group), len(price), len(digits),
            np.log1p(r.value), len(digits) - len(digits.rstrip("0")),
            1900 <= r.value <= 2035, r.value % 5 == 0, not digits,
            has(r"₽|руб|р\.?$", price), has(r"[тк]|мл|лям", price),
            has(r"[,\.]", price), has(r"\s", price), has(r"[а-я]", price),
            len(left), len(right), len(sentence), len(prev), len(reply),
            not left.strip(" .,!?()"), not right.strip(" .,!?()"), "?" in right,
            right.startswith("?"), has(r"\bза *$", left), has(r"\b(до|по|в|на|от) *$", left),
            has(r"\b(за|до|максимум|бюджет|предлагаю|есть|только|хотя бы|дам)\W*$", left),
            has(r"\d\s*[-–—]\s*$", left), has(r"^[-–—]\s*\d", right),
            has(MEASURE, right), has(r"\d", left), has(r"\d", right),
            at > 0 and original[at-1].isalpha(), original[at+len(price):at+len(price)+1].isalpha(),
            has(OFFER, left[-35:]), has(OFFER, right[:35]), has(OFFER, sentence),
            has(OTHER, sentence), has(OTHER, left[-25:]), has(OTHER, right[:25]),
            has(OFFER, prev), has(OFFER, reply), has(REPLY, reply),
            has(r"\d", prev), has(r"\d", reply), price in prev, price in reply,
            has(r"цен|бюдж|сумм|сколько|предл|почем|торг|рассчит", prev),
            has(r"цен|бюдж|сумм|сколько|предл|почем|торг|рассчит", reply),
            reply.startswith("продавец"), prev.startswith("продавец"),
            has(BUDGET, sentence), has(BUDGET, left[-30:]), has(BUDGET, right[:25]),
            has(DISCOUNT, sentence), has(DISCOUNT, left[-25:]), has(DISCOUNT, right[:25]),
            has(ASK, prev) and prev.startswith("продавец"),
            has(ASK, r.before[-150:]), has(REPLY, r.after[:150]),
            has(r"мало|дешев|не интерес|не отдам|смешно|низк|не готов|не продам", r.after[:130]),
            has(r"не (?:готов|куплю|возьму)|дорог|наш[её]л|предложили|видел|бра[лт]", sentence),
            has(r"(?:за|до|от|на|по) *\d+[.,]?\d*\s*[-–—]\s*$", left),
            has(r"\d\s*(?:или|до|[-–—])\s*$", left),
            has(r"^(?:или|до|[-–—])\s*\d", right),
            has(r"\b(?:за|до) *\d+", r.before), has(r"\b(?:за|до) *\d+", r.after),
        ])
    return np.asarray(result, dtype=np.float32)


def words(r):
    tokens = re.findall(r"ЦЕНА|[а-яa-z]+|\d+|[?!%]", context(r))
    center = tokens.index("ЦЕНА")
    tokens[center] = "цена"
    return " ".join(
        [f"l{j}_{w[:5]}" for j, w in enumerate(tokens[:center][::-1][:3])]
        + [f"r{j}_{w[:5]}" for j, w in enumerate(tokens[center+1:center+4])]
        + ["w_" + w[:5] for w in tokens]
        + ["p_" + w[:5] for w in r.before.split("|")[-1].split()[-10:]]
        + ["a_" + w[:5] for w in r.after.split("|")[0].split()[:10]]
    )


def fit_classic(train):
    train_chats, train_rows = train
    y = np.array([c.price == train_chats[c.chat].target for c in train_rows])
    dense = features(*train)
    bag = CountVectorizer(binary=True, min_df=10)
    x_words = bag.fit_transform(map(words, train_rows))
    x = hstack([dense, x_words], format="csr", dtype=np.float32)
    params = dict(objective="binary", num_leaves=24, learning_rate=0.05, min_data_in_leaf=15,
                  feature_fraction=0.75, lambda_l2=2, seed=42, num_threads=4, verbosity=-1,
                  force_col_wise=True, deterministic=True)
    model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=230)

    cat = CatBoostClassifier(iterations=550, depth=6, learning_rate=0.075, l2_leaf_reg=3,
                             random_seed=42, thread_count=5, verbose=False, allow_writing_files=False)
    cat.fit(x, y)

    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True, max_features=90000)
    x_char = tfidf.fit_transform(map(context, train_rows))
    scaler = StandardScaler()
    x = hstack([csr_matrix(scaler.fit_transform(dense) * 0.18), x_char * 3, x_words * 0.35])
    lr = LogisticRegression(C=1.5, max_iter=500, solver="liblinear", random_state=42)
    lr.fit(x, y)
    return bag, model, cat, tfidf, scaler, lr


def score_classic(fitted, target):
    bag, model, cat, tfidf, scaler, lr = fitted
    chats, rows = target
    if not rows:
        return {key: np.array([]) for key in ("LightGBM", "CatBoost", "TF-IDF + LR", "Classic")}
    dense = features(chats, rows)
    binary = bag.transform(map(words, rows))
    tree_x = hstack([dense, binary], format="csr", dtype=np.float32)
    char = tfidf.transform(map(context, rows))
    linear_x = hstack([csr_matrix(scaler.transform(dense) * 0.18), char * 3, binary * 0.35])
    scores = {
        "LightGBM": model.predict(tree_x, num_threads=4),
        "CatBoost": cat.predict_proba(tree_x)[:, 1],
        "TF-IDF + LR": lr.predict_proba(linear_x)[:, 1],
    }
    scores["Classic"] = np.mean(list(scores.values()), axis=0)
    return scores
