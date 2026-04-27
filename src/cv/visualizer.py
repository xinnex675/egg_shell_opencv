"""
src/cv/visualizer.py
检测结果可视化模块
"""

import cv2
import numpy as np

from ..fusion.estimator import EggEstimation
from ..utils.config import Config


class ResultVisualizer:
    """绘制碎片轮廓和更易读的结果报告图"""

    def __init__(self, cfg: Config):
        vis_cfg = cfg.visualization
        self.colors = [(c[2], c[1], c[0]) for c in vis_cfg.group_colors]
        self.font_scale = vis_cfg.font_scale
        self.show_contours = vis_cfg.show_contours
        self.show_centroids = vis_cfg.show_centroids
        self.show_labels = vis_cfg.show_labels

    def draw_top_view(self, image_bgr: np.ndarray, result: EggEstimation, mask: np.ndarray) -> np.ndarray:
        vis = image_bgr.copy()

        overlay = np.zeros_like(vis)
        overlay[mask > 0] = (180, 230, 200)
        vis = cv2.addWeighted(vis, 0.82, overlay, 0.18, 0)

        for idx, frag in enumerate(result.fragments):
            color = self.colors[idx % len(self.colors)]

            if self.show_contours:
                cv2.drawContours(vis, [frag.contour], -1, color, 2)

            if self.show_centroids:
                cx, cy = int(frag.centroid[0]), int(frag.centroid[1])
                cv2.circle(vis, (cx, cy), 5, color, -1)

            if self.show_labels:
                cx, cy = int(frag.centroid[0]), int(frag.centroid[1])
                cv2.putText(
                    vis,
                    f"F{idx + 1}",
                    (cx - 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.7, self.font_scale * 1.5),
                    color,
                    2,
                    cv2.LINE_AA,
                )

        return vis

    def draw_mask_only(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        colored[mask > 0] = (100, 230, 140)
        return cv2.addWeighted(image_bgr, 0.6, colored, 0.4, 0)

    def compose_triplet_report(
        self,
        top_view: np.ndarray,
        side_a_view: np.ndarray,
        side_b_view: np.ndarray,
        result: EggEstimation,
    ) -> np.ndarray:
        target_top_h = 820
        target_side_h = 360

        top_view = self._resize_to_height(top_view, target_top_h)
        side_a_view = self._resize_to_height(side_a_view, target_side_h)
        side_b_view = self._resize_to_height(side_b_view, target_side_h)

        side_width = max(side_a_view.shape[1], side_b_view.shape[1])
        side_a_view = self._pad_to_width(side_a_view, side_width)
        side_b_view = self._pad_to_width(side_b_view, side_width)

        top_card = self._frame_view(top_view, "Top View")
        side_a_card = self._frame_view(side_a_view, "Side A")
        side_b_card = self._frame_view(side_b_view, "Side B")

        right_col = np.vstack([side_a_card, side_b_card])
        target_h = max(top_card.shape[0], right_col.shape[0])
        top_card = self._pad_to_height(top_card, target_h)
        right_col = self._pad_to_height(right_col, target_h)

        image_grid = np.hstack([top_card, right_col])
        summary = self._build_summary_panel(image_grid.shape[1], result)
        details = self._build_detail_panel(image_grid.shape[1], result)
        return np.vstack([summary, image_grid, details])

    def _build_summary_panel(self, width: int, result: EggEstimation) -> np.ndarray:
        panel_h = 260
        panel = np.zeros((panel_h, width, 3), dtype=np.uint8)
        panel[:] = (18, 20, 28)

        cv2.putText(
            panel,
            f"Estimated Egg Count: {result.egg_count:.2f}",
            (28, 62),
            cv2.FONT_HERSHEY_DUPLEX,
            1.75,
            (80, 220, 160),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Method: {result.method}",
            (28, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05,
            (220, 225, 235),
            2,
            cv2.LINE_AA,
        )

        bar_x, bar_y = 28, 134
        bar_w = width - 56
        bar_h = 24
        conf_w = int(bar_w * result.confidence)
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 55, 65), -1)
        cv2.rectangle(panel, (bar_x, bar_y), (bar_x + conf_w, bar_y + bar_h), (70, 195, 130), -1)

        stats_lines = [
            f"Confidence: {result.confidence:.0%}    Fragments: {len(result.fragments)}",
            f"Shell area: {result.total_shell_area:.0f}px2",
            f"Average area per egg: {result.avg_egg_area:.1f}px2",
        ]
        y = 194
        for line in stats_lines:
            cv2.putText(
                panel,
                line,
                (28, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.98,
                (175, 180, 190),
                2,
                cv2.LINE_AA,
            )
            y += 32
        return panel

    def _build_detail_panel(self, width: int, result: EggEstimation) -> np.ndarray:
        vote_lines = self._format_vote_lines(result.method_votes, width)
        note_lines = self._format_note_lines(result.notes, width)
        all_lines = vote_lines + note_lines
        if not all_lines:
            all_lines = ["No extra details"]

        line_h = 42
        panel_h = 36 + line_h * len(all_lines) + 20
        panel = np.zeros((panel_h, width, 3), dtype=np.uint8)
        panel[:] = (24, 28, 36)

        y = 52
        for idx, line in enumerate(all_lines):
            color = (135, 190, 135) if idx < len(vote_lines) else (210, 215, 225)
            cv2.putText(
                panel,
                line,
                (28, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.88 if idx < len(vote_lines) else 0.82,
                color,
                2,
                cv2.LINE_AA,
            )
            y += line_h
        return panel

    def _format_vote_lines(self, votes, width: int):
        if not votes:
            return []
        segments = [
            f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in votes.items()
        ]
        return self._wrap_segments("Metrics", segments, width, approx_char_px=18)

    def _format_note_lines(self, notes, width: int):
        lines = []
        max_chars = max(26, width // 20)
        for note in notes[:5]:
            chunks = self._wrap_text(note, max_chars)
            for idx, chunk in enumerate(chunks):
                prefix = "Note" if idx == 0 else "..."
                lines.append(f"{prefix}: {chunk}")
        return lines

    @staticmethod
    def _wrap_segments(prefix: str, segments, width: int, approx_char_px: int = 18):
        max_chars = max(22, width // approx_char_px)
        lines = []
        current = f"{prefix}: "
        for seg in segments:
            add = seg if current.endswith(": ") else f" | {seg}"
            if len(current) + len(add) > max_chars:
                lines.append(current)
                current = f"     {seg}"
            else:
                current += add
        lines.append(current)
        return lines

    @staticmethod
    def _wrap_text(text: str, max_chars: int):
        words = text.split()
        if not words:
            return [text]
        lines = []
        current = words[0]
        for word in words[1:]:
            if len(current) + 1 + len(word) <= max_chars:
                current += " " + word
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines

    @staticmethod
    def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
        if image.shape[0] == target_h:
            return image
        target_w = max(1, int(image.shape[1] * (target_h / image.shape[0])))
        return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _pad_to_width(image: np.ndarray, target_w: int) -> np.ndarray:
        if image.shape[1] >= target_w:
            return image
        pad_total = target_w - image.shape[1]
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return cv2.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(20, 22, 30))

    @staticmethod
    def _pad_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
        if image.shape[0] >= target_h:
            return image
        pad_total = target_h - image.shape[0]
        pad_top = pad_total // 2
        pad_bottom = pad_total - pad_top
        return cv2.copyMakeBorder(image, pad_top, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=(20, 22, 30))

    @staticmethod
    def _frame_view(image: np.ndarray, title: str) -> np.ndarray:
        pad = 14
        title_h = 56
        framed = cv2.copyMakeBorder(image, title_h, pad, pad, pad, cv2.BORDER_CONSTANT, value=(20, 22, 30))
        cv2.putText(
            framed,
            title,
            (18, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.02,
            (230, 235, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(framed, (0, 0), (framed.shape[1] - 1, framed.shape[0] - 1), (70, 75, 90), 2)
        return framed
