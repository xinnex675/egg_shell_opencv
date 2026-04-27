"""
src/fusion/pair_estimator.py
三视图体积密度法估算器
"""

from typing import List, Tuple

import cv2
import numpy as np

from ..cv.segmentor import ShellFragment
from ..utils.config import Config
from ..utils.io import get_logger
from .estimator import EggEstimation, VolumeDensityEstimator

logger = get_logger("fusion.pair_estimator")


class DualViewEggEstimator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.volume_estimator = VolumeDensityEstimator(cfg)

    def estimate(
        self,
        top_fragments: List[ShellFragment],
        side_a_fragments: List[ShellFragment],
        side_b_fragments: List[ShellFragment],
        top_shape: Tuple[int, ...],
        side_a_shape: Tuple[int, ...],
        side_b_shape: Tuple[int, ...],
    ) -> Tuple[EggEstimation, np.ndarray, np.ndarray, np.ndarray]:
        top_mask = self._mask_from_fragments(top_shape, top_fragments)
        side_a_mask = self._mask_from_fragments(side_a_shape, side_a_fragments)
        side_b_mask = self._mask_from_fragments(side_b_shape, side_b_fragments)

        self._assign_fragment_labels(top_fragments)
        self._assign_fragment_labels(side_a_fragments)
        self._assign_fragment_labels(side_b_fragments)

        top_metrics = self._top_metrics(top_mask, top_fragments)
        side_a_metrics = self._side_metrics(side_a_mask, "A")
        side_b_metrics = self._side_metrics(side_b_mask, "B")

        result = self.volume_estimator.estimate_from_metrics(
            top_fragments=top_fragments,
            side_a_fragments=side_a_fragments,
            side_b_fragments=side_b_fragments,
            top_metrics=top_metrics,
            side_a_metrics=side_a_metrics,
            side_b_metrics=side_b_metrics,
            top_shape=top_shape,
            side_a_shape=side_a_shape,
            side_b_shape=side_b_shape,
        )
        return result, top_mask, side_a_mask, side_b_mask

    @staticmethod
    def _mask_from_fragments(image_shape: Tuple[int, ...], fragments: List[ShellFragment]) -> np.ndarray:
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if fragments:
            cv2.drawContours(mask, [f.contour for f in fragments], -1, 255, -1)
        return mask

    @staticmethod
    def _assign_fragment_labels(fragments: List[ShellFragment]) -> None:
        for idx, frag in enumerate(sorted(fragments, key=lambda item: item.area, reverse=True)):
            frag.egg_group = idx

    @staticmethod
    def _top_metrics(mask: np.ndarray, fragments: List[ShellFragment]):
        mask_area = float(np.count_nonzero(mask))
        if not fragments:
            return {"mask_area": 0.0, "hull_area": 0.0}

        pts = np.vstack([f.contour.reshape(-1, 2) for f in fragments]).astype(np.float32)
        hull = cv2.convexHull(pts)
        hull_area = max(float(cv2.contourArea(hull)), mask_area, 1.0)
        return {"mask_area": mask_area, "hull_area": hull_area}

    @staticmethod
    def _side_metrics(mask: np.ndarray, label: str):
        mask_area = float(np.count_nonzero(mask))
        if mask_area <= 0:
            return {
                "mask_area": 0.0,
                "bbox_h": 0.0,
                "bbox_w": 0.0,
                "bbox_area": 0.0,
                "width_fill": 0.0,
            }

        ys, xs = np.where(mask > 0)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bbox_h = float(max(1, y1 - y0 + 1))
        bbox_w = float(max(1, x1 - x0 + 1))
        bbox_area = bbox_h * bbox_w

        cropped = mask[y0:y1 + 1, x0:x1 + 1] > 0
        row_widths = cropped.sum(axis=1).astype(np.float32)
        width_fill = float(np.mean(row_widths / max(bbox_w, 1.0))) if row_widths.size else 0.0

        logger.info(
            "侧视图%s体积特征: area=%.1f bbox=(%.1f, %.1f) width_fill=%.3f",
            label,
            mask_area,
            bbox_w,
            bbox_h,
            width_fill,
        )
        return {
            "mask_area": mask_area,
            "bbox_h": bbox_h,
            "bbox_w": bbox_w,
            "bbox_area": bbox_area,
            "width_fill": width_fill,
        }
