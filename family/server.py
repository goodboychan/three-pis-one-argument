"""The one program every device runs. Environment variables choose who it is.

ROLE        grandpa, parent or kid (required)
MODEL       mobilenet_v1, mobilenet_v3 or mobilenet_v4 (default: the role's own)
YIELD       how large a probability gap this device gives up over (default: the role's own)
MODERATOR   1 on the device that runs rounds
PEER_GRANDPA, PEER_PARENT, PEER_KID   http://address:port of the others (moderator only)
CAMERA      webcam device, default /dev/video0 (moderator only)
SPEAKER     ALSA sound card, default Headphones; VOLUME in percent, default 100 (moderator only)
VOICE       0 to leave the voices out and argue in silence
PORT        default 8080        THREADS   default 4        TIMEOUT   seconds, default 3

POST /classify  JPEG or PNG -> this device's top 5
POST /rebut     {"ranked": [...], "others": {...}} -> keep or change the answer
POST /voice     {"who": ..., "text": ...} -> the line as sound, 16-bit mono at 22,050 Hz
POST /round     JPEG or PNG -> a whole round as JSON, or text with ?format=text (moderator only)
POST /play      take a photo with the webcam and play a round, same replies (moderator only)
GET  /          the stage: the photo, the family and their speech bubbles (moderator only)
GET  /last      the last round as JSON (moderator only)
GET  /now       which line is being said; ?after=VERSION waits for the next change (moderator only)
POST /skip      go to the next line        POST /replay   perform the last round again
GET  /photo     the photo of the last round (moderator only)
GET  /health
"""
import io
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

from . import lines, models
from .camera import Camera, CameraError
from .debate import DEFAULT_YIELD, SPEAKING_ORDER, Decision, Guess, decide, run_round
from .labels import Labels
from .stage import VOICE_WAIT, Speaker, Stage

MAX_BODY = 12 * 1024 * 1024
HERE = Path(__file__).parent
PAGES = {"/": ("stage.html", "text/html; charset=utf-8"),
         "/font.woff2": ("fonts/grandstander.woff2", "font/woff2")}


def board_name():
    """"Raspberry Pi 5" on a Raspberry Pi 5, or None on a computer that does not say."""
    try:
        name = Path("/proc/device-tree/model").read_text().strip("\0\n ")
    except OSError:
        return None
    name = name.split(" Rev ")[0].replace(" Model B Plus", "B+").replace(" Model B", "B")
    return name.replace("Pi 5B", "Pi 5")


def open_photo(body):
    image = Image.open(io.BytesIO(body), formats=("JPEG", "PNG"))
    return ImageOps.exif_transpose(image)  # phones store "turn me upright" separately


class Device:
    def __init__(self, role, model=None, yield_width=None, threads=4, voice=True):
        if role not in SPEAKING_ORDER:
            raise ValueError(f"ROLE must be one of {', '.join(SPEAKING_ORDER)}, not {role!r}")
        self.role = role
        self.model_name = model or models.DEFAULT_MODEL[role]
        self.yield_width = DEFAULT_YIELD[role] if yield_width is None else yield_width
        self.board = board_name()
        self.labels = Labels()
        self.model = models.load(self.model_name, threads)
        self.lock = threading.Lock()  # the interpreters are not safe to share between requests
        self.model(Image.new("RGB", (320, 240)))  # the first run is slow; do it before serving
        self.voice = None
        if voice:
            from .voice import Voice
            self.voice = Voice(threads)
            self.voice_lock = threading.Lock()

    def say(self, body):
        request = json.loads(body)
        with self.voice_lock:
            return self.voice.say(request["who"], request["text"][:400]).tobytes()

    def classify(self, body):
        image = open_photo(body)
        with self.lock:
            start = time.perf_counter()
            probs = self.model(image)
            ms = (time.perf_counter() - start) * 1000
        return {"role": self.role, "model": self.model_name, "board": self.board, "ms": round(ms, 1),
                "ranked": [[g.label, g.prob] for g in self.labels.top5(probs)]}

    def rebut(self, body):
        request = json.loads(body)
        ranked = [Guess(label, prob) for label, prob in request["ranked"]]
        return decide(self.role, ranked, request["others"], self.yield_width).to_dict()


class Moderator:
    def __init__(self, urls, timeout, camera=None, speaker=None, home="parent"):
        self.urls, self.timeout, self.camera = urls, timeout, camera
        self.stage = Stage(self.fetch_voice, speaker, home) if speaker else None
        self.last = None  # (photo, result) of the last round
        self.rounds = 0
        self.pool = ThreadPoolExecutor(16)
        self.lock = threading.Lock()  # one argument at a time

    def post(self, role, path, body):
        request = urllib.request.Request(self.urls[role] + path, data=body)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def ask_all(self, path, bodies):
        """POST to several devices at once; leave out those that fail or run out of time."""
        jobs = {role: self.pool.submit(self.post, role, path, body) for role, body in bodies.items()}
        wait(jobs.values(), timeout=self.timeout)
        replies = {}
        for role, job in jobs.items():
            if not job.done():
                print(f"{role} {path}: no answer in {self.timeout} s", flush=True)
            elif job.exception():
                print(f"{role} {path}: {job.exception()}", flush=True)
            else:
                replies[role] = job.result()
        return replies

    def fetch_voice(self, role, who, text):
        request = urllib.request.Request(self.urls[role] + "/voice", json.dumps({"who": who, "text": text}).encode())
        with urllib.request.urlopen(request, timeout=VOICE_WAIT) as response:
            return response.read()

    def play(self):
        return self.round(self.camera.shoot())

    def round(self, body):
        open_photo(body)  # a broken photo is the sender's error, not three sleeping devices
        with self.lock:
            start = time.perf_counter()
            replies = self.ask_all("/classify", {role: body for role in self.urls})
            opinions = {role: [Guess(*g) for g in reply["ranked"]] for role, reply in replies.items()}

            def ask(role, ranked, others):
                request = json.dumps({"ranked": replies[role]["ranked"], "others": others}).encode()
                reply = self.ask_all("/rebut", {role: request}).get(role)
                return reply and Decision(**reply)

            answers, decisions, label = run_round(opinions, ask)
            seconds = time.perf_counter() - start
            script = lines.write_script(self.urls, opinions, decisions, answers, label, self.rounds)
            self.rounds += 1
            result = {"round": self.rounds, "verdict": label, "answers": answers,
                      "seconds": round(seconds, 3), "script": script, "opinions": replies,
                      "decisions": [d.to_dict() for d in decisions]}
            self.last = body, result
            if self.stage:
                self.stage.perform(result)
            return result


class Handler(BaseHTTPRequestHandler):
    device: Device
    moderator: Moderator | None

    def reply(self, status, payload, kind="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if self.moderator and path in PAGES:
            name, kind = PAGES[path]
            return self.reply(200, (HERE / name).read_bytes(), kind)
        if self.moderator and path == "/last":
            return self.reply(200, self.moderator.last[1] if self.moderator.last else {"round": 0})
        if self.moderator and self.moderator.stage and path == "/now":
            after = parse_qs(url.query).get("after", ["-1"])[0]
            return self.reply(200, self.moderator.stage.wait(int(after) if after.isdecimal() else -1))
        if self.moderator and path == "/photo" and self.moderator.last:
            photo = self.moderator.last[0]
            return self.reply(200, photo, "image/png" if photo.startswith(b"\x89PNG") else "image/jpeg")
        if path != "/health":
            return self.reply(404, {"error": "not found"})
        self.reply(200, {"role": self.device.role, "model": self.device.model_name,
                         "yield": self.device.yield_width, "moderator": self.moderator is not None})

    def do_POST(self):
        url = urlsplit(self.path)
        routes = {"/classify": self.device.classify, "/rebut": self.device.rebut}
        if self.moderator:
            routes["/round"] = self.moderator.round
        if url.path == "/play" and self.moderator:
            try:
                return self.reply_round(self.moderator.play(), url)
            except (CameraError, OSError) as error:
                return self.reply(503, {"error": f"camera: {error}"})
        if self.moderator and self.moderator.stage and url.path in ("/skip", "/replay"):
            if url.path == "/skip":
                self.moderator.stage.skip()
            elif self.moderator.last:
                self.moderator.stage.perform(self.moderator.last[1])
            return self.reply(200, {})
        if self.device.voice:
            routes["/voice"] = self.device.say
        if url.path not in routes:
            return self.reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(411, {"error": "Content-Length required"})
        if not 0 < length <= MAX_BODY:
            return self.reply(413, {"error": f"body must be 1 to {MAX_BODY} bytes"})
        try:
            result = routes[url.path](self.rfile.read(length))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            return self.reply(400, {"error": f"{type(error).__name__}: {error}"})
        if url.path == "/voice":
            return self.reply(200, result, "application/octet-stream")
        if url.path == "/round":
            return self.reply_round(result, url)
        self.reply(200, result)

    def reply_round(self, result, url):
        if parse_qs(url.query).get("format") == ["text"]:
            text = "".join(f"{line['role'].upper():>9}  {line['text']}\n" for line in result["script"])
            return self.reply(200, text.encode(), "text/plain; charset=utf-8")
        self.reply(200, result)


def main():
    env = os.environ
    port = int(env.get("PORT", 8080))
    role = env.get("ROLE", "")
    device = Device(role, env.get("MODEL"), float(env["YIELD"]) if env.get("YIELD") else None,
                    int(env.get("THREADS", 4)), env.get("VOICE") != "0")
    moderator = None
    if env.get("MODERATOR") == "1":
        urls = {r: env.get(f"PEER_{r.upper()}", "").rstrip("/") for r in SPEAKING_ORDER}
        urls[role] = f"http://127.0.0.1:{port}"
        moderator = Moderator({r: u for r, u in urls.items() if u}, float(env.get("TIMEOUT", 3)),
                              Camera(env.get("CAMERA", "/dev/video0")),
                              Speaker(env.get("SPEAKER", "Headphones"), int(env.get("VOLUME", 100))), role)
    Handler.device, Handler.moderator = device, moderator
    print(f"{role} is awake on port {port}: {device.model_name}, yield {device.yield_width}", flush=True)
    ThreadingHTTPServer(("", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
