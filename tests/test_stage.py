import threading
import time
import unittest
from unittest import mock

from family import stage
from family.stage import Speaker, Stage


class FakeSpeaker:
    def __init__(self, seconds=0):
        self.seconds, self.played = seconds, []

    def play(self, sound, stop):
        self.played.append(sound)
        stop.wait(self.seconds)


def a_round(number=1):
    voices = ("kid", "parent", "moderator", "moderator")  # grandpa is asleep
    return {"round": number, "opinions": {"kid": 0, "parent": 0},
            "script": [{"voice": voice, "text": f"line {n}"} for n, voice in enumerate(voices)]}


@mock.patch.multiple(stage, LOOK=0, BREATH=0, VOICE_WAIT=1, reading_time=lambda text: 0)
class Performing(unittest.TestCase):
    def finish(self, theatre, timeout=3):
        seen, version, end = [], -1, time.monotonic() + timeout
        while time.monotonic() < end:
            now = theatre.wait(version, .5)
            version = now["version"]
            seen.append(now["line"])
            if now["done"] and now["line"] is not None:
                return seen
        self.fail(f"still going after {timeout} s: {seen}")

    def test_every_device_makes_its_own_voice_and_lines_play_in_order(self):
        asked, speaker = [], FakeSpeaker()

        def fetch(role, who, text):
            asked.append((role, who))
            time.sleep(.1 if role == "kid" else 0)  # the first voice is the slowest
            return text
        theatre = Stage(fetch, speaker)
        theatre.perform(a_round())
        self.assertEqual(self.finish(theatre)[-1], 4)
        self.assertEqual(speaker.played, ["line 0", "line 1", "line 2", "line 3"])
        self.assertCountEqual(asked, [("kid", "kid"), ("parent", "parent")] + [("parent", "moderator")] * 2)

    def test_a_missing_voice_does_not_stop_the_round(self):
        def fetch(role, who, text):
            if role == "kid":
                raise OSError("no route to host")
            return text
        theatre = Stage(fetch, speaker := FakeSpeaker())
        theatre.perform(a_round())
        self.finish(theatre)
        self.assertEqual(speaker.played, ["line 1", "line 2", "line 3"])

    def test_skip_moves_on_to_the_next_line(self):
        theatre = Stage(lambda role, who, text: text, speaker := FakeSpeaker(30))
        theatre.perform(a_round())
        for count in range(1, 5):
            while len(speaker.played) < count:
                time.sleep(.005)
            theatre.skip()
        self.finish(theatre)

    def test_a_new_round_interrupts_the_old_one(self):
        theatre = Stage(lambda role, who, text: text, speaker := FakeSpeaker(30))
        theatre.perform(a_round(1))
        while not speaker.played:
            time.sleep(.005)
        start = time.monotonic()
        speaker.seconds = 0
        theatre.perform(a_round(2))
        self.finish(theatre)
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(theatre.state["round"], 2)

    def test_without_a_sound_card_the_timing_stays(self):
        speaker = Speaker("no-such-card")
        start = time.monotonic()
        speaker.play(bytes(stage.RATE), threading.Event())  # half a second
        self.assertAlmostEqual(time.monotonic() - start, .5, delta=.2)


class Encoding(unittest.TestCase):
    def test_a_diphthong_is_one_symbol(self):
        from family.voice import Voice, phonemes
        try:
            voice = Voice(1)
        except Exception as error:
            self.skipTest(f"no voice model here: {error}")
        eye, a = voice.ids["aɪ"][0], voice.ids["a"][0]
        ids = voice.encode(phonemes("my", voice.accent)[0])
        self.assertIn(eye, ids)
        self.assertNotIn(a, ids)
        self.assertEqual((ids[0], ids[-1]), (voice.ids["^"][0], voice.ids["$"][0]))

    def test_every_member_says_something(self):
        from family.voice import CAST, RATE, Voice
        try:
            voice = Voice(2)
        except Exception as error:
            self.skipTest(f"no voice model here: {error}")
        self.assertEqual(RATE, stage.RATE)
        for who in CAST:
            sound = voice.say(who, "Computer mouse, 54 percent.")
            self.assertGreater(len(sound), RATE // 2)
            self.assertGreater(abs(sound).max(), 20000)


if __name__ == "__main__":
    unittest.main()
