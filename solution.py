import argparse
from pathlib import Path

import numpy as np

from prices import (NONE, VERTICALS, candidates, check_answer, evaluate, filter_scores, predict,
                    read_chats, training_set, write_answer)

CACHE = Path("artifacts/classic.joblib")
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def prepare(chats):
    return chats, candidates(chats)


def report(name, chats, predictions):
    scores = evaluate(chats, predictions)
    print(f"{name:16}", *(f"{s:10.5f}" for s in scores), flush=True)


def header():
    print(f"{'Модель':16}", *(f"{v:>10}" for v in (*VERTICALS, "macro-F1")))


def cross_validate(chats):
    from sklearn.model_selection import StratifiedKFold
    from classic import fit_classic, score_classic

    split = StratifiedKFold(4, shuffle=True, random_state=42)
    strata = [c.vertical + str(c.target != NONE) for c in chats]
    out = {t: [NONE] * len(chats) for t in THRESHOLDS}
    for fold, (train_idx, val_idx) in enumerate(split.split(chats, strata), 1):
        train = prepare([chats[i] for i in train_idx])
        valid = prepare([chats[i] for i in val_idx])
        scores = score_classic(fit_classic(train), valid)["Classic"]
        for t in THRESHOLDS:
            for i, price in zip(val_idx, predict(*valid, scores, t), strict=True):
                out[t][i] = price
        print(f"Готово разбиений: {fold}/4", flush=True)
    header()
    for t, predictions in out.items():
        report(f"Classic {t:.2f}", chats, predictions)


def validate(train, valid, args):
    from classic import fit_classic, score_classic

    chats, rows = valid
    header()
    report("Максимум", chats, predict(*valid, [1 + r.value for r in rows], 1))
    scores = score_classic(fit_classic(train), valid)
    if args.bert:
        from neural import fit_bert

        runs = []
        for seed in (42, 123):
            epochs = list(fit_bert(train, valid, seed=seed, local=args.local_model))
            runs.append(np.mean(epochs[-2:], axis=0))
        scores["RuBERT"] = np.mean(runs, axis=0)
        scores["Classic + BERT"] = (scores["RuBERT"] + 3 * scores["Classic"]) / 4
    for name, s in scores.items():
        report(name, chats, predict(*valid, s, args.threshold))
    filtered = filter_scores(rows, scores["Classic"])
    report("Classic + rules", chats, predict(*valid, filtered, args.threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "cv", "predict", "fast", "check"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--test", type=Path, help="Другой путь к test.csv")
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    parser.add_argument("--bert", action="store_true", help="Сравнить также RuBERT на val")
    parser.add_argument("--local-model", type=Path, help="Каталог с весами и токенизатором")
    parser.add_argument("--threshold", type=float, default=0.40)
    args = parser.parse_args()
    if args.bert and args.mode != "validate":
        parser.error("--bert доступен для validate")
    if not 0 <= args.threshold <= 1:
        parser.error("Порог должен быть от 0 до 1")
    if args.mode == "cv":
        cross_validate(training_set(read_chats(args.data / "train.csv")))
        return

    path = args.data / "val.csv" if args.mode == "validate" else args.test or args.data / "test.csv"
    chats = read_chats(path)
    if args.mode == "check":
        check_answer(chats, args.out)
        print(f"OK: {args.out}, {len(chats)} диалогов")
        return

    import joblib
    from classic import fit_classic, score_classic

    target = prepare(chats)
    if args.mode == "fast":
        if not CACHE.is_file():
            parser.error("Сначала запустите predict для создания кэша")
        fitted = joblib.load(CACHE)
    else:
        train = read_chats(args.data / "train.csv")
        if args.mode == "predict":
            train += read_chats(args.data / "val.csv")
        train = training_set(train)
        if {c.id for c in train} & {c.id for c in chats}:
            raise ValueError("Пересечение chat_id между обучением и оценкой")
        print(f"Обучение: {len(train)}, прогноз: {len(chats)}", flush=True)
        if args.mode == "validate":
            validate(prepare(train), target, args)
            return
        fitted = fit_classic(prepare(train))
        CACHE.parent.mkdir(exist_ok=True)
        joblib.dump(fitted, CACHE)

    scores = score_classic(fitted, target)["Classic"]
    predictions = predict(*target, filter_scores(target[1], scores), args.threshold)
    write_answer(chats, predictions, args.out)
    print(f"{args.out}: {len(chats)} строк, {predictions.count(NONE)} NONE. Проверка пройдена.")


if __name__ == "__main__":
    main()
