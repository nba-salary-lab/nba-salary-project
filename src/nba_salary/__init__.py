"""NBA 2025-26 球员薪资回归研究 — 模块化核心代码库。"""

from .config import (
    ADVANCED_CANDIDATES,
    ADVANCED_FEATURES,
    ALPHA,
    CORE_FEATURES,
    DEFAULT_DATA_PATH,
    EXPECTED_N,
    EXPECTED_SHA256,
    FULL_TRADITIONAL_FEATURES,
    PROJECT_ROOT,
    RANDOM_SEED,
    Y_COL,
)
from .data import load_dataset, verify_rate_definitions

__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_DATA_PATH",
    "EXPECTED_N",
    "EXPECTED_SHA256",
    "Y_COL",
    "CORE_FEATURES",
    "FULL_TRADITIONAL_FEATURES",
    "ADVANCED_FEATURES",
    "ADVANCED_CANDIDATES",
    "RANDOM_SEED",
    "ALPHA",
    "load_dataset",
    "verify_rate_definitions",
]
