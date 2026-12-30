"""Everybody's voice: one Piper model with many speakers, run locally on the CPU.

espeak-ng turns the text into phonemes, the model turns those into sound. Pitch and pace then
make a kid and a grandpa out of two adult readers.
"""
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent.parent / "models"))
RATE = 22050


@dataclass(frozen=True)
class Cast:
    speaker: int
    pitch: float = 1.0  # above 1 is higher
    pace: float = 1.0  # above 1 is slower
    tremble: float = 0.0  # how far the pitch wobbles, five times a second


CAST = {
    "kid": Cast(27, pitch=1.3, pace=0.88),  # speaker p310 of the VCTK corpus
    "parent": Cast(108, pace=0.95),  # p362
    "grandpa": Cast(76, pitch=0.9, pace=1.05, tremble=0.015),  # p254
    "moderator": Cast(29, pitch=1.08, pace=0.93),  # p334
}


def phonemes(text, voice="en-us"):
    """Text -> one phoneme string per sentence. Punctuation stays in: the model pauses on it."""
    sentences = []
    for sentence in re.findall(r"[^.?!]+[.?!]*", text):
        parts = []
        for clause, mark in re.findall(r"([^,;:.?!]+)([,;:.?!]?)", sentence):
            if clause.strip():
                ipa = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", voice, "--", clause.strip()],
                                     capture_output=True, text=True, check=True, timeout=10).stdout
                parts.append(" ".join(ipa.split()) + mark)
        if parts:
            sentences.append(" ".join(parts))
    return sentences


def trim(x, margin=int(RATE * 0.03)):
    """Cut the silence the model leaves at both ends, so that the family interrupts quickly."""
    loud = np.flatnonzero(abs(x) > 0.02 * abs(x).max())
    return x[max(0, loud[0] - margin):loud[-1] + 3 * margin] if len(loud) else x


class Voice:
    def __init__(self, threads=4):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        path = MODEL_DIR / "voice.onnx"
        self.net = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        config = json.loads(path.with_suffix(".json").read_text())
        self.ids, self.accent = config["phoneme_id_map"], config["espeak"]["voice"]
        # Longest first: a diphthong such as "aɪ" is one symbol to the model, not two.
        self.symbols = re.compile("|".join(map(re.escape, sorted(self.ids, key=len, reverse=True))))
        self.noise = config["inference"]["noise_scale"], config["inference"]["noise_w"]

    def say(self, who, text):
        """Return the line as 16-bit mono samples at RATE."""
        return self.speak(CAST[who], text)

    def encode(self, sentence):
        ids = [*self.ids["^"], *self.ids["_"]]
        for symbol in self.symbols.findall(sentence):
            ids += [*self.ids[symbol], *self.ids["_"]]
        return ids + self.ids["$"]

    def speak(self, cast, text):
        pause = np.zeros(int(RATE * 0.18), np.float32)
        sound = []
        for sentence in phonemes(text, self.accent):
            ids = self.encode(sentence)
            audio = self.net.run(None, {
                "input": np.array([ids], np.int64),
                "input_lengths": np.array([len(ids)], np.int64),
                # Changing the pitch below also changes the length, so ask for the opposite here.
                "scales": np.array([self.noise[0], cast.pace * cast.pitch, self.noise[1]], np.float32),
                "sid": np.array([cast.speaker], np.int64)})[0].squeeze()
            sound += [trim(audio), pause]
        x = np.concatenate(sound[:-1])
        speed = cast.pitch * (1 + cast.tremble * np.sin(2 * np.pi * 5 * np.arange(int(len(x) / cast.pitch)) / RATE))
        x = np.interp(np.cumsum(speed), np.arange(len(x)), x)
        # Small passive speakers need every bit of level: even out the loudness, round off the peaks.
        x = np.tanh(x / (np.sqrt(np.mean(x[abs(x) > 0.02] ** 2)) + 1e-6) * 0.3) if x.any() else x
        return (x / max(abs(x).max(), 1e-6) * 0.98 * 32767).astype("<i2")
