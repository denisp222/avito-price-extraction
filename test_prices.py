import csv
import tempfile
import unittest
from pathlib import Path

from prices import (Chat, NONE, candidates, check_answer, evaluate, filter_scores, numeric, predict,
                    spans, training_set, write_answer)


def chat(key, text, target=NONE):
    return Chat(key, "Goods", [{"side": False, "text": text}], target)


class TestPrices(unittest.TestCase):
    def test_fragments(self):
        for text, expected in [
            ("За 12,5к заберу", ["12,5к"]),
            ("До 15 000 ₽?", ["15 000 ₽"]),
            ("Бюджет 1\u00a0000\u00a0₽.", ["1\u00a0000\u00a0₽"]),
            ("Максимум 13 тысяч.", ["13 тысяч"]),
            ("Предлагаю 1 млн 200", ["1 млн 200"]),
            ("За шесть сотен?", ["шесть сотен"]),
            ("Дам 2,5–3 млн", ["2,5", "3 млн"]),
            (r"<PHONE-#0> \uD83E\uDE02", []),
            ("Дам 40 т.р.", ["40 т.р."]),
        ]:
            with self.subTest(text=text):
                self.assertEqual([text[i:j] for i, j in spans(text)], expected)

    def test_scale(self):
        self.assertEqual(numeric("12,5к"), 12500)
        self.assertEqual(numeric("2 000 000 ₽"), 2000000)

    def test_context_position(self):
        from classic import words

        row = candidates([chat("007", "Цена высокая, за 500 отдадите?")])[0]
        tokens = words(row).split()
        self.assertIn("l0_за", tokens)
        self.assertIn("r0_отдад", tokens)

    def test_seller_and_threshold(self):
        chats = [chat("007", "12 тысяч"), chat("008", "Дорого"), chat("009", "В 15")]
        chats[0].messages += [{"side": True, "text": "За 14"},
                              {"side": False, "text": "Могу 13 тысяч"}]
        chats[1].messages.insert(0, {"side": True, "text": "За 15"})
        rows = candidates(chats)
        self.assertEqual([r.price for r in rows], ["12 тысяч", "13 тысяч", "15"])
        self.assertEqual(predict(chats, rows, [0.7, 0.9, 0.1], 0.45), ["13 тысяч", NONE, NONE])

    def test_metric(self):
        truth = ["13 тысяч", NONE, "8.5к", "шесть сотен", NONE]
        chats = [chat(str(i), "", t) for i, t in enumerate(truth)]
        predictions = ["13 тысяч", "1 лям", "8к", NONE, NONE]
        scores = evaluate(chats, predictions)
        self.assertAlmostEqual(scores[0], 1/3)
        self.assertAlmostEqual(scores[-1], 1/12)

    def test_false_offers(self):
        chats = [chat("1", "За 100 не готов купить, могу за 80"),
                 chat("2", "Нужно 10 соток"), chat("3", "200 рублей скинете на дорогу?"),
                 chat("4", "За 900 заберу")]
        rows = candidates(chats)
        scores = filter_scores(rows, [0.99, 0.75, 0.8, 0.9, 0.9])
        self.assertEqual(predict(chats, rows, scores, 0.4), ["80", NONE, NONE, "900"])

    def test_conflicts(self):
        a = chat("1", "Дам 50", "50")
        b = chat("2", "За 10", "10")
        self.assertEqual(training_set([a, a, b, chat("2", "За 10")]), [a])

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "answer.csv"
            chats = [chat("007", "За 12,5к"), chat("010", "Нет")]
            write_answer(chats, ["12,5к", NONE], out)
            with out.open(encoding="utf-8", newline="") as f:
                self.assertEqual(list(csv.reader(f))[1], ["007", "12,5к"])
            self.assertIn('007,"12,5к"', out.read_text(encoding="utf-8"))
            for bad in ["007,12\n007,NONE", "007,\n010,NONE", "7,NONE\n010,NONE"]:
                out.write_text("chat_id,target_price\n" + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    check_answer(chats, out)


if __name__ == "__main__":
    unittest.main()
