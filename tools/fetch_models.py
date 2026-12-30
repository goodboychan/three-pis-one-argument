"""Download the three models and the voice, and check them against known SHA-256 sums."""
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/onnx-community"
# "vctk" for Piper, trained on the VCTK corpus (CC BY 4.0).
VOICE = ("https://huggingface.co/rhasspy/piper-voices/resolve/b35e8d70c72a6e090b48d2886a80bce91d8a9593"
         "/en/en_GB/vctk/medium/en_GB-vctk-medium.onnx")
FILES = {
    "mobilenet_v1_0.25_224_quant.tflite": (
        "http://download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_0.25_224_quant.tgz",
        "ce8f61fe3e4e29560c4ea8038e4b91eb354be330fc428348b9645bd1e7de03bf"),
    "mobilenetv3_large_100.onnx": (
        f"{HF}/mobilenetv3_large_100.ra_in1k/resolve/ded3e24c1c5a7972b79cf589903e00353a253217/onnx/model.onnx",
        "a88a7545cb3fbafffeb6f09140d56c88f73cebf6a892cd80cf8c5ce4f2a0293d"),
    "mobilenetv4_conv_medium.onnx": (
        f"{HF}/mobilenetv4_conv_medium.e500_r256_in1k/resolve/46483fa826d2e19a097d182e35d1988f51c2180b/onnx/model.onnx",
        "f67257da6f91c00cd1d063a61a377718f004305c1299360a5c077e4c2b02b67a"),
    "voice.onnx": (VOICE, "fc3d92d266b1a6c03af2a38215e0eee430ca7fb360f641d7c3dcb17c7670c0f3"),
    "voice.json": (f"{VOICE}.json", "8cc5a7678bf893c35cb6fde5d0812fb7e2b63e1eef54db250afd525277471f2d"),
}


def main(target):
    target.mkdir(parents=True, exist_ok=True)
    for name, (url, want) in FILES.items():
        path = target / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == want:
            print(f"{name}: already here")
            continue
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if url.endswith(".tgz"):
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                data = archive.extractfile(f"./{name}").read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            sys.exit(f"{name}: SHA-256 is {got}, expected {want}")
        path.write_bytes(data)
        print(f"{name}: {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "models"))
