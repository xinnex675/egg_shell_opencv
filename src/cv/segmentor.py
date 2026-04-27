"""
src/cv/segmentor.py
传统CV蛋壳碎片分割模块

职责：
  - 颜色掩膜（白/棕蛋壳 HSV 范围）
  - Canny 边缘辅助分割
  - 形态学清理
  - 碎片几何特征提取（面积、圆度、凸包比、曲率、颜色得分）
"""

import cv2
import numpy as np
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from ..utils.config import Config
from ..utils.io import get_logger

logger = get_logger("cv.segmentor")


@dataclass
class ShellFragment:
    """单个蛋壳碎片的全部属性"""
    contour: np.ndarray
    area: float
    perimeter: float
    bbox: Tuple[int, int, int, int]   # x, y, w, h
    centroid: Tuple[float, float]
    circularity: float                 # 4πA/P²，完整圆=1
    curvature_mean: float              # 椭圆轴比，越接近1越圆
    convexity: float                   # area / convex_hull_area
    color_score: float                 # 蛋壳颜色得分 0~1
    vlm_score: float = 0.0             # CLIP 语义得分（外部填充）
    egg_group: int = -1                # 聚类分配的鸡蛋编号


class ShellSegmentor:
    """
    多策略蛋壳碎片分割器

    用法：
        seg = ShellSegmentor(cfg)
        mask, fragments = seg.segment(image_bgr)
    """

    def __init__(self, cfg: Config):
        cv_cfg = cfg.cv
        self.min_area = cv_cfg.min_fragment_area
        self.max_area_ratio = cv_cfg.max_fragment_area_ratio
        self.morph_k = cv_cfg.morph_kernel_size
        self.morph_open  = cv_cfg.morph_iterations_open
        self.morph_close = cv_cfg.morph_iterations_close

        w = cv_cfg.white_shell_hsv
        b = cv_cfg.brown_shell_hsv
        self.white_lower = np.array(w.lower)
        self.white_upper = np.array(w.upper)
        self.brown_lower = np.array(b.lower)
        self.brown_upper = np.array(b.upper)

    def segment(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, List[ShellFragment]]:
        """
        主入口。

        Returns:
            mask       -- uint8 掩膜图（255=蛋壳区域）
            fragments  -- 碎片列表
        """
        h, w = image_bgr.shape[:2]
        max_area = int(h * w * self.max_area_ratio)

        hsv  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # 1. 颜色掩膜
        mask_white = cv2.inRange(hsv, self.white_lower, self.white_upper)
        mask_brown = cv2.inRange(hsv, self.brown_lower, self.brown_upper)
        mask_color = cv2.bitwise_or(mask_white, mask_brown)

        # 2. Canny 边缘辅助（捕捉颜色掩膜遗漏的薄碎片）
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 25, 90)
        kernel_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_edge = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_e, iterations=2)

        # 3. 融合 & 形态学清理
        mask = cv2.bitwise_or(mask_color, mask_edge)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (self.morph_k, self.morph_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=self.morph_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=self.morph_close)
        mask = cv2.dilate(mask, kernel, iterations=1)

        # 4. 提取轮廓 → 碎片
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fragments = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > max_area:
                continue
            frag = self._extract_features(cnt, area, image_bgr, hsv)
            fragments.append(frag)

        logger.info(f"分割完成：检测到 {len(fragments)} 个候选碎片")
        return mask, fragments

    def _extract_features(self, cnt, area, image_bgr, hsv) -> ShellFragment:
        """提取单个碎片的几何与颜色特征"""
        # 周长
        perimeter = max(cv2.arcLength(cnt, True), 1.0)

        # 质心
        M = cv2.moments(cnt)
        denom = M["m00"] + 1e-9
        cx = M["m10"] / denom
        cy = M["m01"] / denom

        # 圆度
        circularity = (4 * math.pi * area) / (perimeter ** 2)

        # 凸包比
        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1.0)
        convexity = area / hull_area

        # 曲率（椭圆轴比）
        if len(cnt) >= 5:
            try:
                _, axes, _ = cv2.fitEllipse(cnt)
                minor, major = min(axes), max(axes)
                curvature_mean = minor / max(major, 1.0)
            except Exception:
                curvature_mean = 0.5
        else:
            curvature_mean = 0.5

        # 颜色得分：低饱和度 + 高明度 = 蛋壳色
        x, y, bw, bh = cv2.boundingRect(cnt)
        roi_hsv = hsv[y:y+bh, x:x+bw]
        mask_local = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask_local, [cnt - np.array([x, y])], 255)
        mean_s = cv2.mean(roi_hsv[:, :, 1], mask=mask_local)[0]
        mean_v = cv2.mean(roi_hsv[:, :, 2], mask=mask_local)[0]
        color_score = max(0.0, 1.0 - mean_s / 85.0) * min(1.0, mean_v / 155.0)

        return ShellFragment(
            contour=cnt,
            area=area,
            perimeter=perimeter,
            bbox=(x, y, bw, bh),
            centroid=(cx, cy),
            circularity=circularity,
            curvature_mean=curvature_mean,
            convexity=convexity,
            color_score=color_score,
        )
