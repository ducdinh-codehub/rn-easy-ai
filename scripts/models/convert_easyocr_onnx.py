# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "torch==2.4.1",
#   "numpy==1.26.4",
#   "pillow==10.4.0",
#   "onnx==1.17.0",
#   "onnxruntime==1.27.0",
# ]
# ///
"""
One-time export of EasyOCR `latin_g2` (Apache-2.0) text recognizer to ONNX.

    uv run scripts/models/convert_easyocr_onnx.py

Steps: download latin_g2.zip from EasyOCR's GitHub release (the .pth is md5-checked) →
PyTorch → one ONNX file with a dynamic input width → check it with ONNX Runtime 1.27.0
(the version rn-easy-ai ships) against PyTorch on rendered Vietnamese lines at several
widths → write the model and its charset to models-out/easyocr-latin-g2/.

Model contract:
    input  "x":      float32 [batch, 1, 64, width]  grayscale, (pixel / 255 - 0.5) / 0.5,
                     width a multiple of 4 (pad on the right by repeating the last column)
    output "logits": float32 [batch, width / 4 - 1, 352]  class 0 = CTC blank,
                     class i = charset[i - 1]

Nothing here trains the model; the weights are used as released.
Based on reactNativeEkyc/ekyc/scripts/convert_easyocr.py (TFLite version).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CHARSET = HERE / "easyocr_latin_g2_charset.json"
OUT = ROOT / "models-out" / "easyocr-latin-g2"
# Downloaded weights are kept here (outside the repo) so reruns skip the download.
CACHE = Path.home() / ".cache" / "ekyc-models"

URL = "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/latin_g2.zip"
API_URL = "https://api.github.com/repos/JaidedAI/EasyOCR/releases/assets/33763604"
ZIP_SIZE = 14284936
# md5 of latin_g2.pth (EasyOCR config.py `md5sum`; it checks the extracted file, not the zip).
MD5 = "469869130aad1a34e8f9086f4262bc59"
HEIGHT = 64
# Widths checked against PyTorch. 300 is not a power of two on purpose.
CHECK_WIDTHS = [128, 256, 300, 512, 1024]
CHECK_TEXTS = ["NGUYỄN VĂN ĐỨC 15/04/1990", "Quê quán: Phường Bến Nghé, Quận 1"]
MODEL_FILE = "easyocr_latin_g2.onnx"


# ---- Model definition: EasyOCR easyocr/model/vgg_model.py + modules.py (Apache-2.0) ----

class VGGFeatureExtractor(nn.Module):
    def __init__(self, input_channel: int, output_channel: int = 256):
        super().__init__()
        oc = [output_channel // 8, output_channel // 4, output_channel // 2, output_channel]
        self.ConvNet = nn.Sequential(
            nn.Conv2d(input_channel, oc[0], 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(oc[0], oc[1], 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(oc[1], oc[2], 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(oc[2], oc[2], 3, 1, 1), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(oc[2], oc[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(oc[3]), nn.ReLU(True),
            nn.Conv2d(oc[3], oc[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(oc[3]), nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(oc[3], oc[3], 2, 1, 0), nn.ReLU(True))

    def forward(self, x):
        return self.ConvNet(x)


class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        recurrent, _ = self.rnn(x)
        return self.linear(recurrent)


class Model(nn.Module):
    def __init__(self, input_channel: int, output_channel: int, hidden_size: int, num_class: int):
        super().__init__()
        self.FeatureExtraction = VGGFeatureExtractor(input_channel, output_channel)
        self.AdaptiveAvgPool = nn.AdaptiveAvgPool2d((None, 1))
        self.SequenceModeling = nn.Sequential(
            BidirectionalLSTM(output_channel, hidden_size, hidden_size),
            BidirectionalLSTM(hidden_size, hidden_size, hidden_size))
        self.Prediction = nn.Linear(hidden_size, num_class)

    def forward(self, x):
        f = self.FeatureExtraction(x)
        # The pooled height is always 1, so a mean over it equals EasyOCR's AdaptiveAvgPool
        # and exports to plain ONNX ops.
        f = f.permute(0, 3, 1, 2).mean(dim=3)
        return self.Prediction(self.SequenceModeling(f).contiguous())


# ---- Helpers ----

def characters() -> list[str]:
    chars = json.loads(CHARSET.read_text(encoding="utf-8"))
    if not isinstance(chars, list) or not all(isinstance(c, str) and len(c) == 1 for c in chars):
        sys.exit(f"{CHARSET} must be a JSON list of single characters")
    return chars


def fetch_zip() -> Path:
    """The weights zip: $LATIN_G2_ZIP if set, else a cached download.

    GitHub sometimes 504s on the release download link for this asset while the
    API asset endpoint still works, so both are tried, with retries.
    """
    manual = os.environ.get("LATIN_G2_ZIP")
    if manual:
        return Path(manual).expanduser()
    CACHE.mkdir(parents=True, exist_ok=True)
    zpath = CACHE / "latin_g2.zip"
    if zpath.exists() and zpath.stat().st_size == ZIP_SIZE:
        return zpath
    part = zpath.with_suffix(".part")
    sources = [(URL, {}), (API_URL, {"Accept": "application/octet-stream"})]
    for attempt in range(1, 4):
        for url, headers in sources:
            try:
                print(f"Downloading {url} (attempt {attempt}/3)")
                req = urllib.request.Request(url, headers={"User-Agent": "rn-easy-ai-convert", **headers})
                with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f)
                part.replace(zpath)
                return zpath
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(f"  {e}")
        time.sleep(5 * attempt)
    sys.exit(f"Download failed. Download {URL} in a browser and rerun with "
             f"LATIN_G2_ZIP=/path/to/latin_g2.zip")


def download(dst: Path) -> Path:
    """Extracts latin_g2.pth and checks it against EasyOCR's md5 (which is of the .pth, not the zip)."""
    with zipfile.ZipFile(fetch_zip()) as z:
        z.extractall(dst)
    pth = dst / "latin_g2.pth"
    md5 = hashlib.md5(pth.read_bytes()).hexdigest()
    if md5 != MD5:
        sys.exit(f"latin_g2.pth: md5 {md5} != {MD5} (wrong or corrupt download; delete {CACHE} and retry)")
    return pth


def load_model(pth: Path, num_class: int) -> Model:
    model = Model(input_channel=1, output_channel=256, hidden_size=256, num_class=num_class)
    state = torch.load(pth, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.eval()


def sample_line(text: str, width: int) -> np.ndarray:
    """A rendered line, preprocessed per the model contract (gray, (x/255-0.5)/0.5, edge padding)."""
    from PIL import Image, ImageDraw, ImageFont
    font = None
    for path in ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(path).exists():
            font = ImageFont.truetype(path, 40)
            break
    if font is None:
        sys.exit("No font with Vietnamese glyphs found for the check image")
    w = int(font.getlength(text)) + 16
    img = Image.new("L", (w, HEIGHT), 255)
    ImageDraw.Draw(img).text((8, 8), text, fill=0, font=font)
    content = min(width, w)
    img = img.resize((content, HEIGHT), Image.BICUBIC)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    out = np.empty((HEIGHT, width), np.float32)
    out[:, :content] = x
    out[:, content:] = x[:, content - 1:content]
    return out


def greedy(logits: np.ndarray, chars: list[str]) -> str:
    idx = logits.argmax(-1)
    out, prev = [], 0
    for i in idx:
        if i != 0 and i != prev:
            out.append(chars[i - 1])
        prev = i
    return "".join(out)


def export(model: Model, path: Path) -> None:
    dummy = torch.zeros(1, 1, HEIGHT, 256)
    torch.onnx.export(
        model, dummy, path,
        input_names=["x"], output_names=["logits"],
        dynamic_axes={"x": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "steps"}},
        opset_version=17,
    )
    import onnx
    onnx.checker.check_model(onnx.load(path))


def check(model: Model, path: Path, chars: list[str]) -> None:
    """ONNX Runtime vs PyTorch, at several widths and texts. Exits on any difference."""
    import onnxruntime as ort
    print(f"Checking with ONNX Runtime {ort.__version__}")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for width in CHECK_WIDTHS:
        for text in CHECK_TEXTS:
            x = sample_line(text, width)[None, None]
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()[0]
            got = sess.run(["logits"], {"x": x})[0][0]
            want_shape = (width // 4 - 1, len(chars) + 1)
            if got.shape != want_shape:
                sys.exit(f"w{width}: output shape {got.shape}, want {want_shape}")
            agree = float((got.argmax(-1) == ref.argmax(-1)).mean())
            torch_text, onnx_text = greedy(ref, chars), greedy(got, chars)
            print(f"  w{width:<5} max |Δlogit| {np.abs(got - ref).max():.5f}  argmax agreement {agree:.3f}  "
                  f"→ {onnx_text!r}")
            if agree < 0.99 or torch_text != onnx_text:
                sys.exit(f"w{width}: ONNX output differs from PyTorch (torch read {torch_text!r})")
    # Batched input gives the same result as one line at a time.
    batch = np.concatenate([sample_line(t, 512)[None, None] for t in CHECK_TEXTS])
    got = sess.run(["logits"], {"x": batch})[0]
    for i, text in enumerate(CHECK_TEXTS):
        single = sess.run(["logits"], {"x": batch[i:i + 1]})[0][0]
        if np.abs(got[i] - single).max() > 1e-3:
            sys.exit("Batched output differs from single-line output")
    print("  batch of 2 matches single-line results")


def main() -> None:
    chars = characters()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model = load_model(download(Path(tmp)), num_class=len(chars) + 1)
        onnx_path = OUT / MODEL_FILE
        export(model, onnx_path)
        check(model, onnx_path, chars)
    charset_path = OUT / "charset.json"
    shutil.copyfile(CHARSET, charset_path)
    for f in [onnx_path, charset_path]:
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        print(f"→ {f.relative_to(ROOT)}  {f.stat().st_size:,} bytes  sha256 {sha}")


if __name__ == "__main__":
    main()
