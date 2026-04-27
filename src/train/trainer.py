"""
src/train/trainer.py
三视图监督回归训练器
"""

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ..cv.segmentor import ShellSegmentor
from ..fusion.estimator import VolumeDensityEstimator
from ..fusion.pair_estimator import DualViewEggEstimator
from ..utils.config import Config
from ..utils.io import get_logger, load_image, save_json

logger = get_logger("train.trainer")


TOP_DIR_TOKENS = ["top", "front", "顶", "正"]
SIDE_A_DIR_TOKENS = ["side_a", "sidea", "left", "a", "侧a", "左"]
SIDE_B_DIR_TOKENS = ["side_b", "sideb", "right", "b", "侧b", "右"]


class CountRegressorTrainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.seg = ShellSegmentor(cfg)
        self.metric_extractor = DualViewEggEstimator(cfg)
        self.estimator = VolumeDensityEstimator(cfg)

    def generate_labels_from_count_dirs(self, data_dir: str, output_csv: str | None = None) -> Dict[str, str | int]:
        root = Path(data_dir)
        rows: List[Tuple[str, float]] = []

        for count_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            try:
                count_value = float(count_dir.name)
            except ValueError:
                continue

            for group_dir in sorted(p for p in count_dir.iterdir() if p.is_dir()):
                triplet = self._resolve_group_triplet(group_dir)
                if triplet is None:
                    logger.warning("跳过 %s: 未找到完整的 top/side_a/side_b 输入", group_dir)
                    continue
                relative_group = group_dir.relative_to(root).as_posix()
                rows.append((relative_group, count_value))

        if not rows:
            raise SystemExit("未找到可用于生成标签的样本。请按 数量/样本/top|side_a|side_b 的结构组织数据。")

        if output_csv is None:
            output_csv = str(root / "generated_labels.csv")

        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["group_id", "count"])
            writer.writerows(rows)

        logger.info("已生成标签文件: %s (%d 条)", output_path, len(rows))
        return {"labels_path": str(output_path), "sample_count": len(rows)}

    def train_from_count_dirs(self, data_dir: str, output_csv: str | None = None) -> Dict[str, float | str]:
        label_info = self.generate_labels_from_count_dirs(data_dir, output_csv)
        metrics = self.train(data_dir, str(label_info["labels_path"]))
        metrics["labels_path"] = str(label_info["labels_path"])
        return metrics

    def train(self, data_dir: str, labels_csv: str) -> Dict[str, float]:
        labels = self._load_labels(labels_csv)
        feature_rows: List[List[float]] = []
        targets: List[float] = []
        used_groups: List[str] = []

        for group_id, true_count in labels:
            group_dir = Path(data_dir) / group_id
            triplet = self._resolve_group_triplet(group_dir)
            if triplet is None:
                logger.warning("跳过 %s: 未找到完整的 top/side_a/side_b 输入", group_id)
                continue

            top_img = load_image(triplet[0])
            side_a_img = load_image(triplet[1])
            side_b_img = load_image(triplet[2])
            if top_img is None or side_a_img is None or side_b_img is None:
                logger.warning("跳过 %s: 图片读取失败", group_id)
                continue

            feature_map = self._extract_feature_map(top_img, side_a_img, side_b_img)
            feature_rows.append([feature_map[name] for name in self.estimator.get_training_feature_names()])
            targets.append(true_count)
            used_groups.append(group_id)

        if len(feature_rows) < 3:
            raise SystemExit("可用于训练的样本不足，至少需要 3 组已标注数据。")

        model, metrics = self._fit_regression(np.array(feature_rows, dtype=np.float32), np.array(targets, dtype=np.float32))
        save_path = self._resolve_model_path()
        save_json(model, save_path)

        logger.info(
            "训练完成: samples=%d mae=%.3f rmse=%.3f model=%s",
            len(used_groups),
            metrics["train_mae"],
            metrics["train_rmse"],
            save_path,
        )
        return {
            "sample_count": len(used_groups),
            "train_mae": metrics["train_mae"],
            "train_rmse": metrics["train_rmse"],
            "model_path": str(save_path),
        }

    def _extract_feature_map(self, top_img, side_a_img, side_b_img) -> Dict[str, float]:
        _, top_frags = self.seg.segment(top_img)
        _, side_a_frags = self.seg.segment(side_a_img)
        _, side_b_frags = self.seg.segment(side_b_img)

        top_mask = self.metric_extractor._mask_from_fragments(top_img.shape, top_frags)
        side_a_mask = self.metric_extractor._mask_from_fragments(side_a_img.shape, side_a_frags)
        side_b_mask = self.metric_extractor._mask_from_fragments(side_b_img.shape, side_b_frags)

        top_metrics = self.metric_extractor._top_metrics(top_mask, top_frags)
        side_a_metrics = self.metric_extractor._side_metrics(side_a_mask, "A")
        side_b_metrics = self.metric_extractor._side_metrics(side_b_mask, "B")

        return self.estimator.build_feature_map(
            top_metrics=top_metrics,
            side_a_metrics=side_a_metrics,
            side_b_metrics=side_b_metrics,
            top_shape=top_img.shape,
            side_a_shape=side_a_img.shape,
            side_b_shape=side_b_img.shape,
        )

    def _fit_regression(self, x: np.ndarray, y: np.ndarray) -> Tuple[Dict, Dict[str, float]]:
        means = x.mean(axis=0)
        scales = x.std(axis=0)
        scales[scales < 1e-6] = 1.0

        x_norm = (x - means) / scales
        ones = np.ones((x_norm.shape[0], 1), dtype=np.float32)
        x_aug = np.hstack([x_norm, ones])

        ridge = 1e-3
        reg = np.eye(x_aug.shape[1], dtype=np.float32) * ridge
        reg[-1, -1] = 0.0
        beta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
        weights = beta[:-1]
        bias = float(beta[-1])

        preds = x_norm @ weights + bias
        mae = float(np.mean(np.abs(preds - y)))
        rmse = float(np.sqrt(np.mean((preds - y) ** 2)))

        model = {
            "feature_names": self.estimator.get_training_feature_names(),
            "means": means.astype(float).tolist(),
            "scales": scales.astype(float).tolist(),
            "weights": weights.astype(float).tolist(),
            "bias": bias,
            "train_mae": mae,
            "train_rmse": rmse,
            "sample_count": int(x.shape[0]),
        }
        return model, {"train_mae": mae, "train_rmse": rmse}

    def _resolve_model_path(self) -> Path:
        path = Path(self.cfg.estimator.get("regression_model", "models/count_regressor.json"))
        if not path.is_absolute():
            root = Path(self.cfg._config_path).resolve().parent.parent
            path = root / path
        return path

    @staticmethod
    def _load_labels(labels_csv: str) -> List[Tuple[str, float]]:
        rows = []
        with open(labels_csv, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                group_id = row.get("group_id") or row.get("sample") or row.get("id") or row.get("folder")
                count = row.get("count") or row.get("egg_count") or row.get("label")
                if group_id is None or count is None:
                    raise SystemExit("labels.csv 需要至少包含 group_id,count 两列。")
                rows.append((group_id.strip(), float(count)))
        return rows

    @staticmethod
    def _find_view_subdir(root: Path, tokens) -> Path | None:
        exact_names = {tok.lower() for tok in tokens}
        for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
            if subdir.name.lower() in exact_names:
                return subdir
        for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
            if any(tok in subdir.name.lower() for tok in exact_names):
                return subdir
        return None

    def _resolve_group_triplet(self, group_dir: Path):
        if not group_dir.exists() or not group_dir.is_dir():
            return None

        top_dir = self._find_view_subdir(group_dir, TOP_DIR_TOKENS)
        side_a_dir = self._find_view_subdir(group_dir, SIDE_A_DIR_TOKENS)
        side_b_dir = self._find_view_subdir(group_dir, SIDE_B_DIR_TOKENS)
        top_img = self._pick_single_image(top_dir)
        side_a_img = self._pick_single_image(side_a_dir)
        side_b_img = self._pick_single_image(side_b_dir)

        if top_img and side_a_img and side_b_img:
            return top_img, side_a_img, side_b_img
        return None

    def _pick_single_image(self, view_dir: Path | None):
        if view_dir is None or not view_dir.exists() or not view_dir.is_dir():
            return None
        exts = {e.lower() for e in self.cfg.dataset.image_extensions}
        images = [p for p in sorted(view_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]
        if len(images) != 1:
            return None
        return images[0]
