"""
src/fusion/estimator.py
Three-view volume-density and supervised regression estimator.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..cv.segmentor import ShellFragment
from ..utils.config import Config
from ..utils.io import get_logger, load_json

logger = get_logger("fusion.estimator")


@dataclass
class EggEstimation:
    egg_count: float
    confidence: float
    total_shell_area: float
    avg_egg_area: float
    fragments: List[ShellFragment] = field(default_factory=list)
    method_votes: Dict[str, float] = field(default_factory=dict)
    method: str = "volume_density_3view"
    notes: List[str] = field(default_factory=list)


@dataclass
class RegressionModel:
    feature_names: List[str]
    means: List[float]
    scales: List[float]
    weights: List[float]
    bias: float
    train_mae: float
    train_rmse: float
    sample_count: int


class VolumeDensityEstimator:
    def __init__(self, cfg: Config):
        est_cfg = cfg.estimator
        self.reference_egg_volume_ratio = float(est_cfg.reference_egg_volume_ratio)
        self.shell_volume_density = float(est_cfg.shell_volume_density)
        self.min_top_coverage = float(est_cfg.get("min_top_coverage", 0.002))
        self.min_side_coverage = float(est_cfg.get("min_side_coverage", 0.002))
        self.min_fragments = int(est_cfg.get("min_fragments", 1))
        self.side_balance_tolerance = float(est_cfg.get("side_balance_tolerance", 0.45))
        self.regression_model_path = Path(est_cfg.get("regression_model", "models/count_regressor.json"))
        self.regression_model = self._load_regression_model(self.regression_model_path)

    def estimate_from_metrics(
        self,
        top_fragments: List[ShellFragment],
        side_a_fragments: List[ShellFragment],
        side_b_fragments: List[ShellFragment],
        top_metrics: Dict[str, float],
        side_a_metrics: Dict[str, float],
        side_b_metrics: Dict[str, float],
        top_shape,
        side_a_shape,
        side_b_shape,
    ) -> EggEstimation:
        all_fragments = list(top_fragments)
        top_img_area = float(top_shape[0] * top_shape[1])
        side_a_img_area = float(side_a_shape[0] * side_a_shape[1])
        side_b_img_area = float(side_b_shape[0] * side_b_shape[1])

        top_coverage = top_metrics["mask_area"] / max(top_img_area, 1.0)
        side_a_coverage = side_a_metrics["mask_area"] / max(side_a_img_area, 1.0)
        side_b_coverage = side_b_metrics["mask_area"] / max(side_b_img_area, 1.0)

        if len(top_fragments) < self.min_fragments:
            return self._empty_result(all_fragments, "Top-view fragments are insufficient for stable volume estimation")
        if len(side_a_fragments) < self.min_fragments:
            return self._empty_result(all_fragments, "Side-A fragments are insufficient for stable volume estimation")
        if len(side_b_fragments) < self.min_fragments:
            return self._empty_result(all_fragments, "Side-B fragments are insufficient for stable volume estimation")
        if top_coverage < self.min_top_coverage:
            return self._empty_result(all_fragments, "Top-view coverage is too low for stable volume estimation")
        if side_a_coverage < self.min_side_coverage:
            return self._empty_result(all_fragments, "Side-A coverage is too low for stable volume estimation")
        if side_b_coverage < self.min_side_coverage:
            return self._empty_result(all_fragments, "Side-B coverage is too low for stable volume estimation")

        feature_map = self.build_feature_map(
            top_metrics=top_metrics,
            side_a_metrics=side_a_metrics,
            side_b_metrics=side_b_metrics,
            top_shape=top_shape,
            side_a_shape=side_a_shape,
            side_b_shape=side_b_shape,
        )

        heuristic_count = feature_map["material_volume"] / max(feature_map["reference_egg_volume"], 1.0)
        confidence = self._confidence(
            top_fragments=top_fragments,
            side_a_fragments=side_a_fragments,
            side_b_fragments=side_b_fragments,
            top_fill=feature_map["top_fill"],
            side_a_fill=feature_map["side_a_fill"],
            side_b_fill=feature_map["side_b_fill"],
            width_mean_fill=feature_map["width_mean_fill"],
            top_coverage=top_coverage,
            side_a_coverage=side_a_coverage,
            side_b_coverage=side_b_coverage,
            balance_factor=feature_map["balance_factor"],
        )

        total_shell_area = float(
            top_metrics["mask_area"] + side_a_metrics["mask_area"] + side_b_metrics["mask_area"]
        )
        votes = {
            "heuristic_count": round(float(heuristic_count), 3),
            "top_fill": round(float(feature_map["top_fill"]), 3),
            "side_a_fill": round(float(feature_map["side_a_fill"]), 3),
            "side_b_fill": round(float(feature_map["side_b_fill"]), 3),
            "avg_height_ratio": round(float(feature_map["avg_height_ratio"]), 3),
            "balance": round(float(feature_map["balance_factor"]), 3),
        }
        notes = [
            f"Three-view volume-density: projected={feature_map['projected_volume']:.0f}, material={feature_map['material_volume']:.0f}, reference={feature_map['reference_egg_volume']:.0f}",
            f"Three-view features: top_fill={feature_map['top_fill']:.2f}, sideA_fill={feature_map['side_a_fill']:.2f}, sideB_fill={feature_map['side_b_fill']:.2f}, avg_height={feature_map['avg_height_px']:.1f}px",
        ]

        final_count = heuristic_count
        method = "volume_density_3view"
        if self.regression_model is not None:
            trained_count = self.predict_with_regression(feature_map)
            final_count = max(0.0, trained_count)
            method = "trained_volume_regression_3view"
            votes["trained_count"] = round(float(trained_count), 3)
            notes.insert(
                0,
                f"Regression override: heuristic={heuristic_count:.2f}, trained={trained_count:.2f}, train_mae={self.regression_model.train_mae:.2f}, samples={self.regression_model.sample_count}",
            )
            confidence = self._blend_regression_confidence(confidence, self.regression_model)

        avg_egg_area = total_shell_area / max(final_count, 1e-6)
        logger.info("Three-view estimation (%s): %.2f", method, final_count)
        return EggEstimation(
            egg_count=float(final_count),
            confidence=confidence,
            total_shell_area=total_shell_area,
            avg_egg_area=float(avg_egg_area),
            fragments=all_fragments,
            method_votes=votes,
            method=method,
            notes=notes,
        )

    def build_feature_map(
        self,
        top_metrics: Dict[str, float],
        side_a_metrics: Dict[str, float],
        side_b_metrics: Dict[str, float],
        top_shape,
        side_a_shape,
        side_b_shape,
    ) -> Dict[str, float]:
        top_img_area = float(top_shape[0] * top_shape[1])
        avg_side_height = float((side_a_shape[0] + side_b_shape[0]) / 2.0)
        volume_space = top_img_area * avg_side_height

        footprint_area = max(top_metrics["hull_area"], top_metrics["mask_area"], 1.0)
        top_fill = float(np.clip(top_metrics["mask_area"] / max(footprint_area, 1.0), 0.0, 1.0))

        avg_height_px = float((side_a_metrics["bbox_h"] + side_b_metrics["bbox_h"]) / 2.0)
        side_a_fill = float(np.clip(side_a_metrics["mask_area"] / max(side_a_metrics["bbox_area"], 1.0), 0.0, 1.0))
        side_b_fill = float(np.clip(side_b_metrics["mask_area"] / max(side_b_metrics["bbox_area"], 1.0), 0.0, 1.0))
        side_a_width_fill = float(np.clip(side_a_metrics["width_fill"], 0.0, 1.0))
        side_b_width_fill = float(np.clip(side_b_metrics["width_fill"], 0.0, 1.0))
        width_mean_fill = (side_a_width_fill + side_b_width_fill) / 2.0

        balance_penalty = min(abs(side_a_fill - side_b_fill), self.side_balance_tolerance)
        balance_factor = 1.0 - balance_penalty / max(self.side_balance_tolerance, 1e-6)

        shape_fill = (
            0.34 * top_fill
            + 0.23 * side_a_fill
            + 0.23 * side_b_fill
            + 0.20 * width_mean_fill
        ) * balance_factor
        shape_fill = float(np.clip(shape_fill, 0.02, 1.0))

        projected_volume = footprint_area * avg_height_px * shape_fill
        material_volume = projected_volume * self.shell_volume_density
        reference_egg_volume = max(volume_space * self.reference_egg_volume_ratio, 1.0)

        return {
            "footprint_ratio": footprint_area / max(top_img_area, 1.0),
            "top_mask_ratio": top_metrics["mask_area"] / max(top_img_area, 1.0),
            "top_fill": top_fill,
            "side_a_fill": side_a_fill,
            "side_b_fill": side_b_fill,
            "side_a_width_fill": side_a_width_fill,
            "side_b_width_fill": side_b_width_fill,
            "width_mean_fill": width_mean_fill,
            "avg_height_px": avg_height_px,
            "avg_height_ratio": avg_height_px / max(avg_side_height, 1.0),
            "balance_factor": balance_factor,
            "shape_fill": shape_fill,
            "projected_volume": projected_volume,
            "projected_volume_ratio": projected_volume / max(volume_space, 1.0),
            "material_volume": material_volume,
            "material_volume_ratio": material_volume / max(volume_space, 1.0),
            "reference_egg_volume": reference_egg_volume,
            "side_a_mask_ratio": side_a_metrics["mask_area"] / max(float(side_a_shape[0] * side_a_shape[1]), 1.0),
            "side_b_mask_ratio": side_b_metrics["mask_area"] / max(float(side_b_shape[0] * side_b_shape[1]), 1.0),
        }

    @staticmethod
    def get_training_feature_names() -> List[str]:
        return [
            "footprint_ratio",
            "top_mask_ratio",
            "top_fill",
            "side_a_fill",
            "side_b_fill",
            "side_a_width_fill",
            "side_b_width_fill",
            "width_mean_fill",
            "avg_height_ratio",
            "balance_factor",
            "shape_fill",
            "projected_volume_ratio",
            "material_volume_ratio",
            "side_a_mask_ratio",
            "side_b_mask_ratio",
        ]

    def predict_with_regression(self, feature_map: Dict[str, float]) -> float:
        model = self.regression_model
        if model is None:
            raise RuntimeError("Regression model is not loaded")

        x = np.array([feature_map[name] for name in model.feature_names], dtype=np.float32)
        means = np.array(model.means, dtype=np.float32)
        scales = np.array(model.scales, dtype=np.float32)
        weights = np.array(model.weights, dtype=np.float32)
        x_norm = (x - means) / np.where(scales == 0, 1.0, scales)
        pred = float(x_norm @ weights + model.bias)
        return pred

    def _confidence(
        self,
        top_fragments: List[ShellFragment],
        side_a_fragments: List[ShellFragment],
        side_b_fragments: List[ShellFragment],
        top_fill: float,
        side_a_fill: float,
        side_b_fill: float,
        width_mean_fill: float,
        top_coverage: float,
        side_a_coverage: float,
        side_b_coverage: float,
        balance_factor: float,
    ) -> float:
        fragment_support = min(1.0, (len(top_fragments) + len(side_a_fragments) + len(side_b_fragments)) / 36.0)
        geometry_support = 1.0 - min(abs(top_fill - ((side_a_fill + side_b_fill) / 2.0)), 1.0)
        coverage_support = float(
            np.clip((top_coverage + side_a_coverage + side_b_coverage) / 0.22, 0.0, 1.0)
        )
        width_support = float(np.clip(width_mean_fill / 0.75, 0.0, 1.0))

        confidence = (
            0.25 * fragment_support
            + 0.25 * geometry_support
            + 0.20 * coverage_support
            + 0.15 * width_support
            + 0.15 * balance_factor
        )
        return float(np.clip(confidence, 0.25, 0.98))

    @staticmethod
    def _blend_regression_confidence(base_confidence: float, model: RegressionModel) -> float:
        error_quality = 1.0 / (1.0 + max(model.train_mae, 0.0))
        sample_quality = min(1.0, model.sample_count / 80.0)
        boosted = 0.55 * base_confidence + 0.25 * error_quality + 0.20 * sample_quality
        return float(np.clip(boosted, 0.25, 0.99))

    @staticmethod
    def _load_regression_model(path: Path) -> Optional[RegressionModel]:
        if not path.exists():
            return None
        try:
            data = load_json(path)
            return RegressionModel(
                feature_names=list(data["feature_names"]),
                means=list(data["means"]),
                scales=list(data["scales"]),
                weights=list(data["weights"]),
                bias=float(data["bias"]),
                train_mae=float(data.get("train_mae", 0.0)),
                train_rmse=float(data.get("train_rmse", 0.0)),
                sample_count=int(data.get("sample_count", 0)),
            )
        except Exception as exc:
            logger.warning("Failed to load trained regression model: %s", exc)
            return None

    @staticmethod
    def _empty_result(fragments: List[ShellFragment], note: str) -> EggEstimation:
        logger.warning(note)
        return EggEstimation(
            egg_count=0.0,
            confidence=0.0,
            total_shell_area=0.0,
            avg_egg_area=0.0,
            fragments=fragments,
            method_votes={"volume_density_3view": 0.0},
            method="volume_density_3view",
            notes=[note],
        )
