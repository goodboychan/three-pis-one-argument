"""The one program every device runs. Environment variables choose who it is.

ROLE        grandpa, parent or kid (required)
MODEL       mobilenet_v1, mobilenet_v3 or mobilenet_v4 (default: the role's own)
YIELD       how large a probability gap this device gives up over (default: the role's own)
MODERATOR   1 on the device that runs rounds
PEER_GRANDPA, PEER_PARENT, PEER_KID   http://address:port of the others (moderator only)
CAMERA      webcam device, default /dev/video0 (moderator only)
PORT        default 8080        THREADS   default 4        TIMEOUT   seconds, default 3

POST /classify  JPEG or PNG -> this device's top 5
POST /rebut     {"ranked": [...], "others": {...}} -> keep or change the answer
POST /round     JPEG or PNG -> a whole round as JSON, or text with ?format=text (moderator only)
POST /play      take a photo with the webcam and play a round, same replies (moderator only)
GET  /photo     the last photo taken by /play (moderator only)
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
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

from . import lines, models
from .camera import Camera, CameraError
from .debate import DEFAULT_YIELD, SPEAKING_ORDER, Decision, Guess, decide, run_round
from .labels import Labels

MAX_BODY = 12 * 1024 * 1024


def open_photo(body):
    image = Image.open(io.BytesIO(body), formats=("JPEG", "PNG"))
    return ImageOps.exif_transpose(image)  # phones store "turn me upright" separately


class Device:
    def __init__(self, role, model=None, yield_width=None, threads=4):
        if role not in SPEAKING_ORDER:
            raise ValueError(f"ROLE must be one of {', '.join(SPEAKING_ORDER)}, not {role!r}")
        self.role = role
        self.model_name = model or models.DEFAULT_MODEL[role]
        self.yield_width = DEFAULT_YIELD[role] if yield_width is None else yield_width
        self.labels = Labels()
        self.model = models.load(self.model_name, threads)
        self.lock = threading.Lock()  # the interpreters are not safe to share between requests
        self.model(Image.new("RGB", (320, 240)))  # the first run is slow; do it before serving

    def classify(self, body):
        image = open_photo(body)
        with self.lock:
            start = time.perf_counter()
            probs = self.model(image)
            ms = (time.perf_counter() - start) * 1000
        return {"role": self.role, "model": self.model_name, "ms": round(ms, 1),
                "ranked": [[g.label, g.prob] for g in self.labels.top5(probs)]}

    def rebut(self, body):
        request = json.loads(body)
        ranked = [Guess(label, prob) for label, prob in request["ranked"]]
        return decide(self.role, ranked, request["others"], self.yield_width).to_dict()


class Moderator:
    def __init__(self, urls, timeout, camera=None):
        self.urls, self.timeout, self.camera = urls, timeout, camera
        self.photo = None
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

    def play(self):
        self.photo = self.camera.shoot()
        return self.round(self.photo)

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

        script = [[r, lines.opening(r, opinions[r][0]) if r in opinions else lines.ABSENT[r]]
                  for r in SPEAKING_ORDER if r in self.urls]
        script += [[d.role, lines.rebuttal(d)] for d in decisions]
        script.append(["moderator", lines.closing(label)])
        return {"verdict": label, "answers": answers, "seconds": round(seconds, 3), "script": script,
                "opinions": replies, "decisions": [d.to_dict() for d in decisions]}


class Handler(BaseHTTPRequestHandler):
    device: Device
    moderator: Moderator | None

    def reply(self, status, payload, kind="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/photo" and self.moderator and self.moderator.photo:
            return self.reply(200, self.moderator.photo, "image/jpeg")
        if self.path != "/health":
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
        if url.path == "/round":
            return self.reply_round(result, url)
        self.reply(200, result)

    def reply_round(self, result, url):
        if parse_qs(url.query).get("format") == ["text"]:
            text = "".join(f"{role.upper():>9}  {line}\n" for role, line in result["script"])
            return self.reply(200, text.encode(), "text/plain; charset=utf-8")
        self.reply(200, result)


def main():
    env = os.environ
    port = int(env.get("PORT", 8080))
    role = env.get("ROLE", "")
    device = Device(role, env.get("MODEL"), float(env["YIELD"]) if env.get("YIELD") else None,
                    int(env.get("THREADS", 4)))
    moderator = None
    if env.get("MODERATOR") == "1":
        urls = {r: env.get(f"PEER_{r.upper()}", "").rstrip("/") for r in SPEAKING_ORDER}
        urls[role] = f"http://127.0.0.1:{port}"
        moderator = Moderator({r: u for r, u in urls.items() if u}, float(env.get("TIMEOUT", 3)),
                              Camera(env.get("CAMERA", "/dev/video0")))
    Handler.device, Handler.moderator = device, moderator
    print(f"{role} is awake on port {port}: {device.model_name}, yield {device.yield_width}", flush=True)
    ThreadingHTTPServer(("", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
