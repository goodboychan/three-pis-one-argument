"""Performs a round out loud, one line at a time, and tells the browsers where it is.

Every device makes its own voice, all at the same time; the moderator collects the sound and
plays it on the one speaker. The bubble changes at the moment a line starts to sound.
"""
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as NotReady

RATE = 22050  # samples per second, 16-bit mono
LOOK = 1.1  # seconds everybody looks at the photo before the first word
BREATH = 0.2  # seconds between two lines
VOICE_WAIT = 25  # seconds to wait for a voice before the line is shown without sound


def reading_time(text):
    return 0.9 + 0.062 * len(text)


class Speaker:
    """An ALSA sound card, by name. Without one, the lines keep their timing but are silent."""

    def __init__(self, card="Headphones", volume=100):
        self.command = ["aplay", "-q", "-D", f"plughw:CARD={card}", "-t", "raw", "-f", "S16_LE",
                        "-c", "1", "-r", str(RATE)]
        self.run(["amixer", "-q", "-c", card, "sset", "PCM", f"{volume}%", "unmute"])

    def run(self, command):
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=5)
            problem = done.returncode and done.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            problem = str(error)
        if problem:
            print(f"speaker: {problem}", flush=True)

    def play(self, sound, stop):
        """Play until the end or until `stop` is set, whichever comes first."""
        end = time.monotonic() + len(sound) / 2 / RATE
        with tempfile.NamedTemporaryFile(suffix=".raw") as file:
            file.write(sound)
            file.flush()
            try:
                player = subprocess.Popen([*self.command, file.name], stderr=subprocess.DEVNULL)
            except OSError:
                stop.wait(end - time.monotonic())
                return
            while player.poll() is None:
                if stop.wait(0.02):
                    player.terminate()
                    player.wait()
                    return
            if player.returncode:
                stop.wait(max(0, end - time.monotonic()))


class Stage:
    def __init__(self, fetch, speaker, home="parent"):
        """fetch(role, who, text) -> the sound of a line, made by the device that plays `role`.

        home is the role of this device, which also speaks for the moderator.
        """
        self.fetch, self.speaker, self.home = fetch, speaker, home
        self.workers = {}  # one queue per device, so that lines are made in speaking order
        self.changed = threading.Condition()
        # Starting from the clock makes a restart look like a change to a waiting browser.
        self.state = {"version": time.time_ns() // 1_000_000, "round": 0, "line": None, "talking": False, "done": True}
        self.cancel = self.skipped = threading.Event()
        self.performance = None
        self.lock = threading.Lock()

    def publish(self, **news):
        with self.changed:
            self.state = {**self.state, **news, "version": self.state["version"] + 1}
            self.changed.notify_all()

    def wait(self, version, timeout=20):
        """The state as soon as it differs from `version`, or after `timeout` seconds."""
        with self.changed:
            self.changed.wait_for(lambda: self.state["version"] != version, timeout)
            return self.state

    def skip(self):
        self.skipped.set()

    def perform(self, result):
        """Start performing a round; one that is still going on stops at once."""
        with self.lock:
            self.cancel.set()
            self.skipped.set()
            if self.performance:
                self.performance.join()
            self.cancel, self.skipped = threading.Event(), threading.Event()
            self.publish(round=result["round"], line=-1, talking=False, done=False)
            sounds = [self.ask(line, result["opinions"]) for line in result["script"]]
            self.performance = threading.Thread(target=self.run, args=(result["script"], sounds), daemon=True)
            self.performance.start()

    def ask(self, line, opinions):
        role = line["voice"] if line["voice"] in opinions else self.home
        worker = self.workers.setdefault(role, ThreadPoolExecutor(1))
        return worker.submit(self.fetch, role, line["voice"], line["text"])

    def run(self, script, sounds):
        self.skipped.wait(LOOK)
        for number, (line, sound) in enumerate(zip(script, sounds)):
            sound = self.collect(sound)
            self.skipped.clear()
            if self.cancel.is_set():  # checked after clear(), so that a cancel is never lost
                break
            self.publish(line=number, talking=True)
            if sound:
                self.speaker.play(sound, self.skipped)
            else:
                self.skipped.wait(reading_time(line["text"]))
            self.publish(talking=False)
            self.skipped.wait(BREATH)
        for sound in sounds:
            sound.cancel()
        if not self.cancel.is_set():
            self.publish(line=len(script), done=True)

    def collect(self, sound):
        """Wait for a voice, but not when somebody skips ahead or it fails."""
        self.skipped.clear()
        deadline = time.monotonic() + VOICE_WAIT
        while time.monotonic() < deadline and not self.skipped.is_set() and not self.cancel.is_set():
            try:
                return sound.result(timeout=0.05)
            except NotReady:
                if sound.done():  # the device itself timed out
                    return None
            except Exception as error:
                print(f"voice: {error}", flush=True)
                return None
        return None
