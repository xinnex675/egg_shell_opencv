"""
最小推理模块：
  - 仅保留顶视图 + 两个侧视图三视图体积密度估算
"""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from ..cv.segmentor import ShellSegmentor
from ..cv.visualizer import ResultVisualizer
from ..fusion.pair_estimator import DualViewEggEstimator
from ..utils.config import Config
from ..utils.io import ensure_dirs, get_logger

logger = get_logger("eval.evaluator")


class Evaluator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.seg = ShellSegmentor(cfg)
        self.visualizer = ResultVisualizer(cfg)
        self.report_dir = Path(cfg.paths.results)
        ensure_dirs(str(self.report_dir))

    def predict_triplet(
        self,
        top_image_bgr: np.ndarray,
        side_a_image_bgr: np.ndarray,
        side_b_image_bgr: np.ndarray,
    ) -> Tuple:
        _, top_frags = self.seg.segment(top_image_bgr)
        _, side_a_frags = self.seg.segment(side_a_image_bgr)
        _, side_b_frags = self.seg.segment(side_b_image_bgr)

        est = DualViewEggEstimator(self.cfg)
        result, final_top_mask, final_side_a_mask, final_side_b_mask = est.estimate(
            top_frags,
            side_a_frags,
            side_b_frags,
            top_image_bgr.shape,
            side_a_image_bgr.shape,
            side_b_image_bgr.shape,
        )

        top_vis = self.visualizer.draw_top_view(top_image_bgr, result, final_top_mask)
        side_a_vis = self.visualizer.draw_mask_only(side_a_image_bgr, final_side_a_mask)
        side_b_vis = self.visualizer.draw_mask_only(side_b_image_bgr, final_side_b_mask)
        vis = self.visualizer.compose_triplet_report(top_vis, side_a_vis, side_b_vis, result)
        return result, vis, final_top_mask, final_side_a_mask, final_side_b_mask
