import itertools
import re
import unittest

from family import lines
from family.debate import SPEAKING_ORDER, Decision, Guess


class Lines(unittest.TestCase):
    def decisions(self):
        for role, other in itertools.permutations(SPEAKING_ORDER, 2):
            base = dict(role=role, was="mug", was_prob=.5, other=other)
            yield Decision(action="agree", label="mug", other_label="mug", other_rank=1, other_prob=.5, **base)
            yield Decision(action="concede", label="bowl", other_label="bowl", other_rank=3, other_prob=.42, **base)
            yield Decision(action="hold", label="mug", other_label="bowl", other_rank=3, other_prob=.42, **base)
            yield Decision(action="hold", label="mug", other_label="bowl", **base)

    def test_every_wording_is_filled_in_and_names_the_final_answer(self):
        for d, turn in itertools.product(self.decisions(), range(6)):
            text = lines.rebuttal(d, turn)
            self.assertNotRegex(text, r"[{}]|None")
            self.assertIn(d.label, text.lower())
            self.assertIn(lines.NAMES[d.other], text)
            self.assertTrue(text[0].isupper(), text)

    def test_a_rank_or_number_is_only_quoted_when_the_model_gave_one(self):
        for d, turn in itertools.product(self.decisions(), range(6)):
            numbers = re.findall(r"\d+ percent", lines.rebuttal(d, turn))
            expected = ["42 percent"] if d.action != "agree" and d.other_rank else []
            self.assertEqual(numbers, expected)

    def test_openings_say_the_answer_and_its_probability(self):
        for role, prob, turn in itertools.product(SPEAKING_ORDER, (.004, .3, .9), range(6)):
            text = lines.opening(role, Guess("mug", prob), turn).lower()
            self.assertIn("mug", text)
            self.assertIn(lines.percent(prob), text)

    def test_neighbouring_rounds_use_different_words(self):
        for d in self.decisions():
            self.assertNotEqual(lines.rebuttal(d, 0), lines.rebuttal(d, 1))

    def test_closing_fits_the_votes(self):
        say = lines.closing
        self.assertIn("everyone agrees", say("mug", dict(kid="mug", parent="mug", grandpa="mug")))
        self.assertIn("eventually", say("mug", dict(kid="mug", parent="mug", grandpa="mug"), persuaded=True))
        self.assertIn("Sorry, Grandpa", say("mug", dict(kid="mug", parent="mug", grandpa="hat")))
        self.assertIn("Two votes", say("mug", dict(kid="mug", parent="mug")))
        self.assertIn("three answers", say(None, dict(kid="a", parent="b", grandpa="c")))
        self.assertIn("awake", say(None, dict(kid="a", parent="b")))


if __name__ == "__main__":
    unittest.main()
