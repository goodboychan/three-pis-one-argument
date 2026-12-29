import unittest

from family.debate import Guess, decide, run_round, verdict


def ranked(*pairs):
    return [Guess(label, prob) for label, prob in pairs]


class Decide(unittest.TestCase):
    def test_concedes_when_gap_is_below_yield_width(self):
        d = decide("kid", ranked(("mug", .5), ("bowl", .2)), {"parent": "bowl"}, .35)
        self.assertEqual((d.action, d.label, d.other, d.other_rank), ("concede", "bowl", "parent", 2))

    def test_holds_when_gap_equals_or_exceeds_yield_width(self):
        me = ranked(("mug", .5), ("bowl", .25))
        self.assertEqual(decide("kid", me, {"parent": "bowl"}, .25).action, "hold")
        self.assertEqual(decide("kid", me, {"parent": "bowl"}, .05).action, "hold")

    def test_holds_when_answer_is_not_in_own_top5(self):
        d = decide("kid", ranked(("mug", .1)), {"parent": "vase"}, 1)
        self.assertEqual((d.action, d.other_rank, d.other_label), ("hold", None, "vase"))

    def test_never_leaves_an_existing_agreement(self):
        d = decide("kid", ranked(("mug", .4), ("bowl", .39)), {"parent": "mug", "grandpa": "bowl"}, .35)
        self.assertEqual((d.action, d.label), ("agree", "mug"))

    def test_two_candidates_picks_own_higher_probability(self):
        me = ranked(("mug", .4), ("bowl", .2), ("vase", .3))
        self.assertEqual(decide("kid", me, {"parent": "bowl", "grandpa": "vase"}, .35).label, "vase")

    def test_two_candidates_tie_goes_to_earlier_speaker(self):
        me = ranked(("mug", .4), ("vase", .2), ("bowl", .2))
        for others in ({"grandpa": "vase", "parent": "bowl"}, {"parent": "bowl", "grandpa": "vase"}):
            self.assertEqual(decide("kid", me, others, .35).label, "bowl")


class Round(unittest.TestCase):
    WIDTHS = {"kid": .35, "parent": .20, "grandpa": .05}

    def play(self, opinions, silent=()):
        def ask(role, mine, others):
            return None if role in silent else decide(role, mine, others, self.WIDTHS[role])
        return run_round(opinions, ask)

    def test_changed_answer_is_seen_by_the_next_speaker(self):
        answers, decisions, result = self.play({
            "grandpa": ranked(("vase", .6)),
            "parent": ranked(("bowl", .5), ("mug", .4)),
            "kid": ranked(("mug", .5), ("bowl", .3)),
        })
        self.assertEqual([d.role for d in decisions], ["kid", "parent", "grandpa"])
        self.assertEqual([d.action for d in decisions], ["concede", "agree", "hold"])
        self.assertEqual(result, "bowl")

    def test_three_way_split_has_no_verdict(self):
        _, _, result = self.play({r: ranked((r, .9)) for r in self.WIDTHS})
        self.assertIsNone(result)

    def test_two_devices_must_agree(self):
        self.assertEqual(self.play({"kid": ranked(("mug", .9)), "parent": ranked(("mug", .5))})[2], "mug")
        self.assertIsNone(self.play({"kid": ranked(("mug", .9)), "parent": ranked(("cat", .5))})[2])

    def test_one_or_zero_devices_have_no_verdict(self):
        self.assertEqual(self.play({"parent": ranked(("mug", .9))}), ({"parent": "mug"}, [], None))
        self.assertEqual(self.play({}), ({}, [], None))

    def test_device_lost_before_its_turn_keeps_its_answer(self):
        answers, decisions, result = self.play(
            {"kid": ranked(("mug", .9)), "parent": ranked(("mug", .5))}, silent=("kid",))
        self.assertEqual((answers["kid"], len(decisions), result), ("mug", 1, "mug"))

    def test_verdict_counts_votes(self):
        self.assertEqual(verdict({"a": "x", "b": "y", "c": "y"}), "y")


if __name__ == "__main__":
    unittest.main()
