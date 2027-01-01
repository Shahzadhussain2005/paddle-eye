"""Pretrained WASB and BlurBall heatmap detectors, run through ONNX Runtime.

The network definitions come from the BlurBall repository in third_party/blurball.
Preprocessing follows its training code: RGB, bilinear warp to 512x288, ImageNet
normalisation, three consecutive frames in and three heatmaps out.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "blurball" / "src"
WIDTH, HEIGHT, FRAMES = 512, 288, 3
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# name: (definition, class, config, weights)
MODELS = {
    "blurball": ("blurball.py", "BlurBall", "blurball.yaml", "weights/blurball_fork/blurball_best.pth"),
    "wasb_tennis": ("hrnet.py", "HRNet", "wasb.yaml", "weights/wasb_tennis/wasb_tennis_best.pth.tar"),
}


class _Config(dict):
    __getattr__ = dict.__getitem__


def _wrap(x):
    return _Config({k: _wrap(v) for k, v in x.items()}) if isinstance(x, dict) else x


def load_torch(name: str):
    import torch
    import yaml

    module_file, cls, config, weights = MODELS[name]
    spec = importlib.util.spec_from_file_location(f"blurball_{cls}", SRC / "models" / module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = _wrap(yaml.safe_load((SRC / "configs" / "model" / config).read_text(encoding="utf-8")))
    net = getattr(module, cls)(cfg)
    # weights_only: a checkpoint can hold data but cannot run code
    net.load_state_dict(torch.load(ROOT / weights, map_location="cpu", weights_only=True)["model_state_dict"])

    class Heatmaps(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.sigmoid(self.net(x)[0])

    return Heatmaps().eval()


def onnx_path(name: str) -> Path:
    return ROOT / "weights" / f"{name}.onnx"


def export(name: str) -> Path:
    import torch

    path = onnx_path(name)
    torch.onnx.export(load_torch(name), (torch.zeros(1, 3 * FRAMES, HEIGHT, WIDTH),), str(path),
                      input_names=["frames"], output_names=["heatmaps"], opset_version=18,
                      dynamo=True, external_data=False)
    return path


def session(name: str, provider: str = "auto"):
    import onnxruntime as ort

    path = onnx_path(name)
    if not path.exists():
        export(name)
    available = ort.get_available_providers()
    if provider == "auto":
        provider = next(p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in available)
    options = ort.SessionOptions()
    if provider == "DmlExecutionProvider":  # DirectML needs the first two; its Gemm fusion rejects BlurBall's graph
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), options, providers=[provider])


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    scale = WIDTH / max(w, h)
    m = np.array([[scale, 0, WIDTH / 2 - scale * w / 2], [0, scale, HEIGHT / 2 - scale * h / 2]])
    small = cv2.warpAffine(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    return ((small.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def blobs(heatmap: np.ndarray, frame_wh: tuple[int, int], threshold: float = 0.5) -> list[tuple[float, float, float]]:
    """(x, y, score) in full-resolution pixels for each blob above threshold, best first."""
    count, labels = cv2.connectedComponents((heatmap > threshold).astype(np.uint8))
    w, h = frame_wh
    scale = WIDTH / max(w, h)
    found = []
    for i in range(1, count):
        ys, xs = np.nonzero(labels == i)
        weight = heatmap[ys, xs]
        total = float(weight.sum())
        found.append((float((xs * weight).sum() / total - WIDTH / 2) / scale + w / 2,
                      float((ys * weight).sum() / total - HEIGHT / 2) / scale + h / 2, total))
    return sorted(found, key=lambda b: -b[2])
