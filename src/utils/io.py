"""
src/utils/io.py
日志、文件 IO、路径工具
"""
import logging
import sys
import os
import json
import shutil
import time
from pathlib import Path
from typing import List, Optional, Union
import cv2
import numpy as np


# ── 日志 ──────────────────────────────────────────────────────────────────────

def get_logger(name: str = "eggshell", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    fmt = logging.Formatter(
        "[%(asctime)s %(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    return logger


# ── 图像 IO ───────────────────────────────────────────────────────────────────

def load_image(path: Union[str, Path]) -> Optional[np.ndarray]:
    """安全加载图像，返回 BGR numpy 数组，失败返回 None。"""
    img = cv2.imread(str(path))
    if img is None:
        get_logger().warning(f"无法加载图像: {path}")
    return img


def save_image(image: np.ndarray, path: Union[str, Path]) -> bool:
    """保存图像，自动创建父目录。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(path), image)


def collect_images(directory: Union[str, Path],
                   extensions: List[str] = None) -> List[Path]:
    """递归收集目录下所有图像文件路径。"""
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
    exts = {e.lower() for e in extensions}
    paths = []
    for f in sorted(Path(directory).rglob("*")):
        if f.suffix.lower() in exts:
            paths.append(f)
    return paths


# ── JSON / YAML ───────────────────────────────────────────────────────────────

def save_json(obj, path: Union[str, Path]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Union[str, Path]) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── 目录管理 ──────────────────────────────────────────────────────────────────

def ensure_dirs(*paths) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def timestamped_dir(base: Union[str, Path], prefix: str = "run") -> Path:
    """创建带时间戳的子目录，用于区分不同训练/评估 run。"""
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = Path(base) / f"{prefix}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ── 进度工具（不依赖 tqdm）────────────────────────────────────────────────────

class SimpleProgress:
    """轻量进度条，不依赖 tqdm。"""
    def __init__(self, total: int, desc: str = "", width: int = 30):
        self.total = total
        self.desc = desc
        self.width = width
        self.current = 0
        self._start = time.time()

    def update(self, n: int = 1):
        self.current = min(self.current + n, self.total)
        filled = int(self.width * self.current / max(self.total, 1))
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = time.time() - self._start
        pct = 100 * self.current / max(self.total, 1)
        print(f"\r{self.desc} [{bar}] {pct:.0f}% {self.current}/{self.total} "
              f"({elapsed:.1f}s)", end="", flush=True)
        if self.current >= self.total:
            print()

    def __enter__(self): return self
    def __exit__(self, *a): pass
