"""One MobileNet per generation. Every model returns 1,000 ImageNet probabilities."""
import os
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent.parent / "models"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop(image, size, crop_pct):
    """Resize the short side to size / crop_pct, then cut out the centre square."""
    short = int(size / crop_pct)
    scale = short / min(image.size)
    image = image.convert("RGB").resize(
        [max(short, round(side * scale)) for side in image.size], Image.BICUBIC)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    return np.asarray(image.crop((left, top, left + size, top + size)))


class TFLiteUint8:
    """MobileNetV1 as Google released it: 1,001 classes, with background first."""

    def __init__(self, path, size, crop_pct, threads):
        from ai_edge_litert.interpreter import Interpreter

        self.size, self.crop_pct = size, crop_pct
        self.net = Interpreter(model_path=str(path), num_threads=threads)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]
        self.output = self.net.get_output_details()[0]

    def __call__(self, image):
        self.net.set_tensor(self.input["index"], crop(image, self.size, self.crop_pct)[None])
        self.net.invoke()
        scale, zero = self.output["quantization"]
        raw = self.net.get_tensor(self.output["index"])[0].astype(np.float32)
        return ((raw - zero) * scale)[1:]


class OnnxFloat:
    """timm exports: normalised NCHW input, logits out."""

    def __init__(self, path, size, crop_pct, threads):
        import onnxruntime

        self.size, self.crop_pct = size, crop_pct
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.net = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def __call__(self, image):
        x = (crop(image, self.size, self.crop_pct).astype(np.float32) / 255 - MEAN) / STD
        logits = self.net.run(None, {self.input: x.transpose(2, 0, 1)[None]})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()


MODELS = {
    "mobilenet_v1": (TFLiteUint8, "mobilenet_v1_0.25_224_quant.tflite", 224, 0.875),
    "mobilenet_v3": (OnnxFloat, "mobilenetv3_large_100.onnx", 224, 0.875),
    "mobilenet_v4": (OnnxFloat, "mobilenetv4_conv_medium.onnx", 256, 0.95),
}
DEFAULT_MODEL = {"grandpa": "mobilenet_v1", "parent": "mobilenet_v3", "kid": "mobilenet_v4"}


def load(name, threads=4):
    kind, filename, size, crop_pct = MODELS[name]
    return kind(MODEL_DIR / filename, size, crop_pct, threads)
