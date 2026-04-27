#!/usr/bin/env python3
"""
EggShell Counter

当前版本支持：
  - 三视图体积密度推理
  - 基于标注数据的监督回归训练
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.eval.evaluator import Evaluator
from src.train.trainer import CountRegressorTrainer
from src.utils.config import load_config
from src.utils.io import collect_images, ensure_dirs, get_logger, load_image, save_image

logger = get_logger("main")

TOP_DIR_TOKENS = ["top", "front", "顶", "正"]
SIDE_A_DIR_TOKENS = ["side_a", "sidea", "left", "a", "侧a", "左"]
SIDE_B_DIR_TOKENS = ["side_b", "sideb", "right", "b", "侧b", "右"]


def build_output_paths(base_dir: Path, img_path: Path):
    top_dir = base_dir / "top"
    side_a_dir = base_dir / "side_a"
    side_b_dir = base_dir / "side_b"
    ensure_dirs(top_dir, side_a_dir, side_b_dir)
    return {
        "result": top_dir / f"{img_path.stem}_result.jpg",
        "top_mask": top_dir / f"{img_path.stem}_mask.png",
        "side_a_mask": side_a_dir / f"{img_path.stem}_side_a_mask.png",
        "side_b_mask": side_b_dir / f"{img_path.stem}_side_b_mask.png",
    }


def find_view_subdir(root: Path, tokens):
    exact_names = {tok.lower() for tok in tokens}
    subdirs = [p for p in root.iterdir() if p.is_dir()]

    for subdir in subdirs:
        if subdir.name.lower() in exact_names:
            return subdir

    for subdir in subdirs:
        if any(tok in subdir.name.lower() for tok in exact_names):
            return subdir
    return None


def pick_single_image(view_dir: Path, extensions):
    if not view_dir or not view_dir.exists() or not view_dir.is_dir():
        return None

    exts = {e.lower() for e in extensions}
    images = [p for p in sorted(view_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]
    if len(images) != 1:
        return None
    return images[0]


def guess_view_path(top_path: Path, view_dir: Path, suffix_tokens):
    stem = top_path.stem
    suffix = top_path.suffix
    candidates = [view_dir / f"{stem}{suffix}"]

    for token in suffix_tokens:
        candidates.append(view_dir / f"{stem}_{token}{suffix}")
        candidates.append(view_dir / f"{stem}-{token}{suffix}")

    replacements = [
        ("top", suffix_tokens[0]),
        ("Top", suffix_tokens[0].capitalize()),
        ("TOP", suffix_tokens[0].upper()),
        ("顶", suffix_tokens[-1]),
        ("正", suffix_tokens[-1]),
    ]
    for old, new in replacements:
        if old in stem:
            candidates.append(view_dir / f"{stem.replace(old, new)}{suffix}")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_grouped_triplets(root: Path, cfg):
    triplets = []
    missing = []

    for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        top_dir = find_view_subdir(group_dir, TOP_DIR_TOKENS)
        side_a_dir = find_view_subdir(group_dir, SIDE_A_DIR_TOKENS)
        side_b_dir = find_view_subdir(group_dir, SIDE_B_DIR_TOKENS)

        top_path = pick_single_image(top_dir, cfg.dataset.image_extensions)
        side_a_path = pick_single_image(side_a_dir, cfg.dataset.image_extensions)
        side_b_path = pick_single_image(side_b_dir, cfg.dataset.image_extensions)

        if top_path and side_a_path and side_b_path:
            triplets.append((top_path, side_a_path, side_b_path))
        elif top_dir or side_a_dir or side_b_dir:
            missing.append(group_dir.name)

    return triplets, missing


def resolve_split_triplets(root: Path, cfg):
    top_dir = find_view_subdir(root, TOP_DIR_TOKENS)
    side_a_dir = find_view_subdir(root, SIDE_A_DIR_TOKENS)
    side_b_dir = find_view_subdir(root, SIDE_B_DIR_TOKENS)
    if not top_dir or not side_a_dir or not side_b_dir:
        return [], []

    top_paths = collect_images(top_dir, cfg.dataset.image_extensions)
    if not top_paths:
        return [], []

    triplets = []
    missing = []
    for top_path in top_paths:
        side_a_path = guess_view_path(top_path, side_a_dir, ["side_a", "a", "left", "侧a", "左"])
        side_b_path = guess_view_path(top_path, side_b_dir, ["side_b", "b", "right", "侧b", "右"])
        if side_a_path is None or side_b_path is None:
            missing.append(top_path.name)
            continue
        triplets.append((top_path, side_a_path, side_b_path))

    return triplets, missing


def resolve_inputs(args, cfg):
    root = Path(args.dir)
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"输入目录不存在: {root}")

    triplets, missing = resolve_grouped_triplets(root, cfg)
    mode = "grouped"
    if not triplets:
        triplets, missing = resolve_split_triplets(root, cfg)
        mode = "split"

    if not triplets:
        raise SystemExit(
            "未找到任何可配对的三视图图片。推荐结构为每组一个子目录，内含 top/、side_a/、side_b/ 三个子文件夹，且每个子文件夹内放 1 张图。"
        )

    if missing:
        logger.warning("以下数据组未找到完整的三视图配对，将跳过: %s", ", ".join(missing))

    logger.info("目录模式(%s)：从 %s 读取 %d 组三视图图像", mode, root, len(triplets))
    return triplets


def cmd_predict(args, cfg):
    ev = Evaluator(cfg)
    output_dir = Path(cfg.paths.results) / "predict"
    ensure_dirs(output_dir / "top", output_dir / "side_a", output_dir / "side_b")

    triplets = resolve_inputs(args, cfg)
    results = []

    for top_path, side_a_path, side_b_path in triplets:
        top_img = load_image(top_path)
        side_a_img = load_image(side_a_path)
        side_b_img = load_image(side_b_path)
        if top_img is None or side_a_img is None or side_b_img is None:
            continue

        t0 = time.time()
        result, vis, top_mask, side_a_mask, side_b_mask = ev.predict_triplet(top_img, side_a_img, side_b_img)
        elapsed = (time.time() - t0) * 1000

        print(f"\n{'─' * 50}")
        print(f"  顶视图  : {top_path.name}")
        print(f"  侧视图A : {side_a_path.name}")
        print(f"  侧视图B : {side_b_path.name}")
        print(f"  估算    : {result.egg_count:.2f} 颗鸡蛋")
        print(f"  置信度  : {result.confidence:.0%}")
        print(f"  方法    : {result.method}")
        print(f"  耗时    : {elapsed:.1f} ms")
        for note in result.notes:
            print(f"  · {note}")

        output_paths = build_output_paths(output_dir, top_path)
        save_image(vis, output_paths["result"])
        print(f"  结果图  : {output_paths['result']}")

        if cfg.visualization.get("save_masks", True):
            save_image(top_mask, output_paths["top_mask"])
            save_image(side_a_mask, output_paths["side_a_mask"])
            save_image(side_b_mask, output_paths["side_b_mask"])
            print(f"  顶视掩码 : {output_paths['top_mask']}")
            print(f"  侧A掩码  : {output_paths['side_a_mask']}")
            print(f"  侧B掩码  : {output_paths['side_b_mask']}")

        results.append(
            {
                "top_image": str(top_path),
                "side_a_image": str(side_a_path),
                "side_b_image": str(side_b_path),
                "egg_count": result.egg_count,
                "confidence": result.confidence,
                "method": result.method,
            }
        )

    print(f"\n处理完成：共 {len(results)} 组三视图图像")
    return results


def cmd_train(args, cfg):
    trainer = CountRegressorTrainer(cfg)
    train_dir = args.train_dir or args.dir
    if not train_dir:
        raise SystemExit("训练模式下请提供 --train-dir")
    if args.labels:
        metrics = trainer.train(train_dir, args.labels)
    else:
        metrics = trainer.train_from_count_dirs(train_dir, args.labels_output)
    print("\n训练完成")
    print(f"  样本数   : {metrics['sample_count']}")
    print(f"  训练MAE  : {metrics['train_mae']:.3f}")
    print(f"  训练RMSE : {metrics['train_rmse']:.3f}")
    if "labels_path" in metrics:
        print(f"  标签文件 : {metrics['labels_path']}")
    print(f"  模型路径 : {metrics['model_path']}")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eggshell",
        description="通过顶视图和两个侧视图估算碎蛋壳体积，并支持监督训练回归模型",
    )
    parser.add_argument(
        "--dir",
        help="预测输入目录；推荐每组一个子目录，内含 top/、side_a/、side_b/ 三个子文件夹，每个子文件夹内放 1 张图；也兼容旧的总目录模式",
    )
    parser.add_argument(
        "--train-dir",
        help="训练输入目录；自动生成标签时按 数量/样本/top|side_a|side_b 的结构读取",
    )
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config/config.yaml）")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出调试日志")
    parser.add_argument("--train", action="store_true", help="进入训练模式")
    parser.add_argument(
        "--labels",
        help="训练标签 CSV；提供后进入训练模式。至少包含 group_id,count 两列，group_id 对应样本文件夹名。",
    )
    parser.add_argument(
        "--labels-output",
        help="自动生成标签时的输出 CSV 路径；未提供时默认写到数据目录下 generated_labels.csv",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.verbose:
        import logging
        get_logger().setLevel(logging.DEBUG)

    for p in [cfg.paths.models, cfg.paths.results]:
        ensure_dirs(p)

    if args.train or args.labels:
        cmd_train(args, cfg)
    else:
        if not args.dir:
            raise SystemExit("预测模式下请提供 --dir")
        cmd_predict(args, cfg)


if __name__ == "__main__":
    main()
