from __future__ import annotations

import copy
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    if v := os.getenv("DEVICE"):
        cfg["device"] = v
    ex = cfg["extract"]
    if v := os.getenv("LLM_BACKEND"):
        ex["backend"] = v
    backend = ex[ex["backend"]]
    if v := os.getenv("LLM_MODEL"):
        backend["model"] = v
    if v := os.getenv("LLM_BASE_URL"):
        backend["base_url"] = v
    return cfg


def get_device(cfg: dict[str, Any]) -> str:
    want = cfg.get("device", "auto")
    if want != "auto":
        return want
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_image(src: str | Path | Image.Image) -> Image.Image:
    img = src if isinstance(src, Image.Image) else Image.open(src)
    img = ImageOps.exif_transpose(img)  # phone photos
    return img.convert("RGB")


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)}")


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(obj) if is_dataclass(obj) else obj
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=to_jsonable), encoding="utf-8")
    return path


@contextmanager
def timer(store: dict[str, float], key: str):
    t0 = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - t0, 3)
