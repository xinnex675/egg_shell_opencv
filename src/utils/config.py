"""
src/utils/config.py
配置加载与合并工具
"""
import yaml
import os
from pathlib import Path
from typing import Any, Dict, Optional


class Config:
    """
    层级配置对象，支持点号访问：cfg.cv.min_fragment_area
    支持从 YAML 文件加载，也支持字典直接构建。
    """
    def __init__(self, data: Dict):
        for k, v in data.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def to_dict(self) -> Dict:
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Config):
                result[k] = v.to_dict()
            else:
                result[k] = v
        return result

    def __repr__(self):
        return f"Config({self.to_dict()})"


def load_config(config_path: Optional[str] = None) -> Config:
    """
    加载配置文件。
    默认查找顺序：
      1. 传入的 config_path
      2. 环境变量 EGGSHELL_CONFIG
      3. 项目根目录 config/config.yaml
    """
    if config_path is None:
        config_path = os.environ.get("EGGSHELL_CONFIG")
    if config_path is None:
        # 自动查找项目根目录
        here = Path(__file__).resolve()
        for parent in here.parents:
            candidate = parent / "config" / "config.yaml"
            if candidate.exists():
                config_path = str(candidate)
                break
    if config_path is None or not Path(config_path).exists():
        raise FileNotFoundError(
            f"找不到配置文件。请指定 --config 参数或设置 EGGSHELL_CONFIG 环境变量。"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = Config(raw)
    cfg._config_path = config_path
    return cfg


def merge_cli(cfg: Config, overrides: Dict[str, Any]) -> Config:
    """
    将命令行参数覆盖合并进配置。
    支持点号路径，例如 {'cv.min_fragment_area': 500}
    """
    data = cfg.to_dict()
    for key_path, value in overrides.items():
        keys = key_path.split(".")
        d = data
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return Config(data)
