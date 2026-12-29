import io
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from family.camera import Camera, CameraError
from family.debate import DEFAULT_YIELD, Guess, decide
from family.labels import Labels
from family.server import Handler, Moderator, open_photo


def fake_device(role, ranked, delay=0):
    """A device without a model: fixed answers, real rules, real HTTP."""

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(delay)
            reply = {"role": role, "ranked": ranked}
            if self.path == "/rebut":
                reply = decide(role, [Guess(*g) for g in ranked], json.loads(body)["others"],
                               DEFAULT_YIELD[role]).to_dict()
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass  # the moderator gave up waiting

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Rounds(unittest.TestCase):
    def setUp(self):
        photo = io.BytesIO()
        Image.new("RGB", (32, 32)).save(photo, "JPEG")
        self.photo = photo.getvalue()

    def play(self, *devices, timeout=2):
        servers = {role: fake_device(role, *rest) for role, *rest in devices}
        for server in servers.values():
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        urls = {role: f"http://127.0.0.1:{s.server_port}" for role, s in servers.items()}
        return Moderator(urls, timeout).round(self.photo)

    def test_full_round_over_http(self):
        result = self.play(("grandpa", [["vase", .6]]), ("parent", [["bowl", .5], ["mug", .4]]),
                           ("kid", [["mug", .5], ["bowl", .3]]))
        self.assertEqual(result["verdict"], "bowl")
        self.assertEqual([line["role"] for line in result["script"]],
                         ["kid", "parent", "grandpa"] * 2 + ["moderator"])

    def test_slow_grandpa_is_declared_asleep(self):
        start = time.perf_counter()
        result = self.play(("grandpa", [["mug", .9]], 2), ("parent", [["mug", .9]]),
                           ("kid", [["mug", .9]]), timeout=.3)
        self.assertLess(time.perf_counter() - start, 1.5)
        self.assertEqual((result["verdict"], "grandpa" in result["answers"]), ("mug", False))
        self.assertIn(("grandpa", "absent"), [(line["role"], line["beat"]) for line in result["script"]])

    def test_phone_photo_is_turned_upright(self):
        exif, photo = Image.Exif(), io.BytesIO()
        exif[0x0112] = 6  # orientation: rotate 90 degrees clockwise
        Image.new("RGB", (40, 20)).save(photo, "JPEG", exif=exif)
        self.assertEqual(open_photo(photo.getvalue()).size, (20, 40))

    def test_broken_photo_is_an_error(self):
        with self.assertRaises(OSError):
            Moderator({}, 1).round(b"hello")


class Stage(unittest.TestCase):
    def get(self, path, moderator):
        handler = type("Quiet", (Handler,), {"moderator": moderator, "log_message": lambda *a: None})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=2) as reply:
            return reply.headers["Content-Type"], reply.read()

    def test_the_moderator_serves_the_page_the_font_and_the_last_round(self):
        moderator = Moderator({}, 1)
        self.assertIn(b"Three Pis, One Argument", self.get("/", moderator)[1])
        self.assertEqual(self.get("/font.woff2", moderator)[1][:4], b"wOF2")
        self.assertEqual(json.loads(self.get("/last", moderator)[1]), {"round": 0})
        moderator.last = b"\x89PNG...", {"round": 1}
        self.assertEqual(self.get("/photo?round=1", moderator), ("image/png", b"\x89PNG..."))

    def test_the_others_serve_no_page(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/", None)
        caught.exception.close()
        self.assertEqual(caught.exception.code, 404)


class WebcamPhoto(unittest.TestCase):
    def camera(self, *command, **options):
        camera = Camera(**options)
        camera.command = list(command)
        return camera

    def test_returns_the_jpeg_only(self):
        camera = self.camera("printf", r"noise\377\330picture")
        self.assertEqual(camera.shoot(), b"\xff\xd8picture")

    def test_failures_are_camera_errors(self):
        for camera in (self.camera("false"), self.camera("true"), self.camera("no-such-tool"),
                       self.camera("sleep", "5", timeout=.1)):
            with self.assertRaises(CameraError):
                camera.shoot()


class Grouping(unittest.TestCase):
    def test_grouped_probabilities_are_added(self):
        labels, probs = Labels(), [0.0] * 1000
        probs[504], probs[968], probs[849] = .3, .3, .4  # coffee mug, cup, teapot
        top = labels.top5(probs)
        self.assertEqual([g.label for g in top[:2]], ["mug", "teapot"])
        self.assertAlmostEqual(top[0].prob, .6)

    def test_every_slot_has_its_own_name(self):
        names = Labels().slot_names
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
