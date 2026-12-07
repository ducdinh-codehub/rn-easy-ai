# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "torch==2.4.1",
#   "torchvision==0.19.1",
#   "numpy==1.26.4",
#   "pillow==10.4.0",
#   "pyyaml==6.0.2",
#   "scipy==1.14.1",
#   "faster-coco-eval==1.6.8",
#   # Imported when D-FINE's src/ loads, though export doesn't use them:
#   "tensorboard==2.18.0",
#   "calflops==0.3.2",
#   "transformers==4.46.3",
#   "loguru==0.7.2",
#   "onnx==1.17.0",
#   "onnxruntime==1.27.0",
# ]
# ///
"""
One-time export of D-FINE-N (Apache-2.0), an 80-class COCO object detector, to ONNX.

    uv run scripts/models/convert_dfine_onnx.py

Steps: download the D-FINE source at a pinned commit and the released dfine_n_coco.pth
(md5-checked) → build the model in deploy mode with its postprocessor, the same
way D-FINE's tools/deployment/export_onnx.py does → one ONNX file → check it with ONNX
Runtime 1.27.0 (the version rn-easy-ai ships) against PyTorch on COCO photos → write the
model and its label names to models-out/dfine-n-coco/.

Model contract:
    input  "images":            float32 [N, 3, 640, 640]  RGB, pixel / 255, resized to
                                640x640 without keeping the aspect ratio (bilinear,
                                antialiased: imageToTensor({ width: 640, height: 640 }))
    input  "orig_target_sizes": int64 [N, 2]  [width, height] to scale the boxes to; pass
                                the photo's size to get boxes in photo pixels
    output "labels":            int64 [N, 300]  index into labels.json (0-79)
    output "boxes":             float32 [N, 300, 4]  x1, y1, x2, y2 in orig_target_sizes pixels
    output "scores":            float32 [N, 300]  0-1, sorted high to low

Nothing here trains the model; the weights are used as released.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "models-out" / "dfine-n-coco"
# Downloads are kept here (outside the repo) so reruns skip them.
CACHE = Path.home() / ".cache" / "rn-easy-ai-models"

# D-FINE master on 2026-08-19. The model code is used unchanged.
DFINE_SHA = "956d1709314c2c6a4df6f34de232054578a7449f"
DFINE_SRC_URL = f"https://codeload.github.com/Peterande/D-FINE/tar.gz/{DFINE_SHA}"
CONFIG = "configs/dfine/dfine_hgnetv2_n_coco.yml"
WEIGHTS_URL = "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth"
WEIGHTS_SIZE = 15489558
WEIGHTS_MD5 = "3a83b9cde1f848152eac2fc8da00628b"
SIZE = 640
MODEL_FILE = "dfine_n_coco.onnx"

# COCO val2017 photos used for the check, with objects the model must find in each.
CHECK_IMAGES = [
    ("http://images.cocodataset.org/val2017/000000039769.jpg", {"cat": 2, "remote": 1}),  # 640x480
    ("http://images.cocodataset.org/val2017/000000000139.jpg", {"person": 1, "tv": 1}),  # 640x426
    ("http://images.cocodataset.org/val2017/000000000632.jpg", {"bed": 1}),  # 640x483
]
CHECK_THRESHOLD = 0.5


# ---- Downloads ----

def fetch(url: str, dest: Path, size: int | None = None) -> Path:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            print(f"Downloading {url} (attempt {attempt}/3)")
            req = urllib.request.Request(url, headers={"User-Agent": "rn-easy-ai-convert"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if size is not None and part.stat().st_size != size:
                sys.exit(f"{url}: got {part.stat().st_size} bytes, want {size}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"  {e}")
            time.sleep(5 * attempt)
    sys.exit(f"Download failed: {url}")


def dfine_source() -> Path:
    """The D-FINE repository at DFINE_SHA, extracted once into the cache."""
    root = CACHE / f"D-FINE-{DFINE_SHA}"
    if not (root / CONFIG).exists():
        archive = fetch(DFINE_SRC_URL, CACHE / f"D-FINE-{DFINE_SHA}.tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
    return root


# ---- Model ----

class Deployed(nn.Module):
    """D-FINE's export wrapper (tools/deployment/export_onnx.py): model + postprocessor."""

    def __init__(self, cfg):
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()

    def forward(self, images, orig_target_sizes):
        return self.postprocessor(self.model(images), orig_target_sizes)


def load_model(src: Path) -> tuple[nn.Module, list[str]]:
    sys.path.insert(0, str(src))
    from src.core import YAMLConfig
    from src.data.dataset.coco_dataset import mscoco_category2name, mscoco_label2category

    cfg = YAMLConfig(str(src / CONFIG))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False  # weights come from the checkpoint
    weights = fetch(WEIGHTS_URL, CACHE / "dfine_n_coco.pth", WEIGHTS_SIZE)
    md5 = hashlib.md5(weights.read_bytes()).hexdigest()
    if md5 != WEIGHTS_MD5:
        sys.exit(f"{weights}: md5 {md5} != {WEIGHTS_MD5} (wrong or corrupt download; delete it and retry)")
    # weights_only=False: the release checkpoint also stores training state. It comes from
    # D-FINE's own release and is md5-checked above.
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    cfg.model.load_state_dict(state)
    labels = [mscoco_category2name[mscoco_label2category[i]] for i in range(len(mscoco_label2category))]
    return Deployed(cfg).eval(), labels


def preprocess(img: Image.Image) -> np.ndarray:
    """Per the model contract; the same as D-FINE's val transforms (Resize + ConvertPILImage)."""
    resized = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return (np.asarray(resized, np.float32) / 255.0).transpose(2, 0, 1)[None]


def export(model: nn.Module, path: Path) -> None:
    images = torch.rand(1, 3, SIZE, SIZE)
    sizes = torch.tensor([[SIZE, SIZE]])
    with torch.no_grad():
        model(images, sizes)
    torch.onnx.export(
        model, (images, sizes), path,
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"],
        dynamic_axes={name: {0: "N"} for name in ["images", "orig_target_sizes", "labels", "boxes", "scores"]},
        opset_version=17,
        do_constant_folding=True,
    )
    import onnx
    onnx.checker.check_model(onnx.load(path))


# ---- Check ----

def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def check(model: nn.Module, path: Path, labels: list[str]) -> None:
    """ONNX Runtime vs PyTorch on COCO photos. Exits on any difference."""
    import onnxruntime as ort
    print(f"Checking with ONNX Runtime {ort.__version__}")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for url, expected in CHECK_IMAGES:
        img = Image.open(io.BytesIO(fetch(url, CACHE / "coco" / url.rsplit("/", 1)[1]).read_bytes()))
        x = preprocess(img)
        sizes = np.array([[img.width, img.height]], np.int64)
        with torch.no_grad():
            want = [t.numpy()[0] for t in model(torch.from_numpy(x), torch.from_numpy(sizes))]
        started = time.perf_counter()
        got = [t[0] for t in sess.run(["labels", "boxes", "scores"], {"images": x, "orig_target_sizes": sizes})]
        ms = (time.perf_counter() - started) * 1000

        # Every confident PyTorch detection must be in the ONNX output with the same label,
        # nearly the same box and score.
        name = url.rsplit("/", 1)[1]
        keep = want[2] > CHECK_THRESHOLD
        for label, box, score in zip(want[0][keep], want[1][keep], want[2][keep]):
            same = (got[0] == label) & (np.abs(got[2] - score) < 1e-3)
            if not any(iou(box, b) > 0.99 for b in got[1][same]):
                sys.exit(f"{name}: ONNX is missing {labels[label]} {score:.3f} at {box.round(1)}")
        if int((got[2] > CHECK_THRESHOLD).sum()) != int(keep.sum()):
            sys.exit(f"{name}: ONNX found {(got[2] > CHECK_THRESHOLD).sum()} objects, PyTorch {keep.sum()}")

        found: dict[str, int] = {}
        for label in got[0][got[2] > CHECK_THRESHOLD]:
            found[labels[label]] = found.get(labels[label], 0) + 1
        for label, count in expected.items():
            if found.get(label, 0) < count:
                sys.exit(f"{name}: expected at least {count} {label}, found {found}")
        print(f"  {name} {img.width}x{img.height}  {ms:.0f} ms  max |Δscore| "
              f"{np.abs(np.sort(got[2]) - np.sort(want[2])).max():.5f}  → {found}")
        if not (got[1][keep] >= -1).all() or not (got[1][keep][:, 2] <= img.width + 1).all():
            sys.exit(f"{name}: boxes are not in photo pixels")


def main() -> None:
    model, labels = load_model(dfine_source())
    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT / MODEL_FILE
    export(model, onnx_path)
    check(model, onnx_path, labels)
    labels_path = OUT / "labels.json"
    labels_path.write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8")
    for f in [onnx_path, labels_path]:
        data = f.read_bytes()
        print(f"→ {f.relative_to(ROOT)}  {len(data):,} bytes  md5 {hashlib.md5(data).hexdigest()}  "
              f"sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
