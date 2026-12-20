"""数据加载、完整性校验与基础摘要。

输入为清洗完成的 2025-26 赛季 NBA 球员薪资分析表（431 行 × 68 列）。
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ADVANCED_FEATURES,
    DEFAULT_DATA_PATH,
    EXPECTED_COLS,
    EXPECTED_N,
    EXPECTED_SHA256,
    FULL_TRADITIONAL_FEATURES,
    SHEET_NAME,
    Y_COL,
)


def compute_sha256(path: Path) -> str:
    """计算文件 SHA-256 哈希，用于确认数据输入未被篡改。"""
    return sha256(path.read_bytes()).hexdigest()


def load_dataset(
    data_path: Path | str = DEFAULT_DATA_PATH,
    verify_hash: bool = True,
) -> pd.DataFrame:
    """读取干净的 431 人数据集并执行基础完整性校验。"""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    if verify_hash:
        actual_hash = compute_sha256(path)
        if actual_hash != EXPECTED_SHA256:
            raise ValueError(
                f"输入文件 SHA-256 不匹配！期望 {EXPECTED_SHA256}，实际 {actual_hash}"
            )

    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    if len(df) != EXPECTED_N or df.shape[1] != EXPECTED_COLS:
        raise ValueError(
            f"数据维度不符：期望 ({EXPECTED_N}, {EXPECTED_COLS})，实际 {df.shape}"
        )
    if not df["Player"].is_unique:
        raise ValueError("Player 列存在重复球员记录。")

    model_cols = [Y_COL, *FULL_TRADITIONAL_FEATURES, *ADVANCED_FEATURES]
    missing = df[model_cols].isna().sum()
    if missing.any():
        bad = missing[missing > 0].to_dict()
        raise ValueError(f"建模核心字段存在缺失值：{bad}")
    if not np.isfinite(df[model_cols].to_numpy(dtype=float)).all():
        raise ValueError("建模核心字段存在无穷大（±inf）数值。")

    return df


def verify_rate_definitions(df: pd.DataFrame) -> pd.DataFrame:
    """核查每分钟派生指标（avg_PTS 等）与原始总量/总分钟数的一致性。"""
    checks = [
        ("avg_PTS", "PTS", "MP"),
        ("avg_AST", "AST", "MP"),
        ("avg_TRB", "TRB", "MP"),
        ("avg_STL", "STL", "MP"),
        ("avg_BLK", "BLK", "MP"),
    ]
    rows = []
    for derived, num, den in checks:
        diff = np.abs(df[derived].to_numpy(float) - df[num].to_numpy(float) / df[den].to_numpy(float))
        rows.append(
            {
                "变量": derived,
                "公式": f"{num} / {den}",
                "样本量": len(df),
                "一致比例": float(np.mean(diff < 1e-12)),
                "最大绝对差异": float(diff.max()),
            }
        )
    return pd.DataFrame(rows)


def infer_age_center(df: pd.DataFrame) -> float:
    """由数据表中的 Age 与 Age_Centered_Sq 反推中心化常数 c。"""
    age = df["Age"].to_numpy(float)
    age_sq = df["Age_Centered_Sq"].to_numpy(float)
    # Age_Centered_Sq = (Age - c)^2 = Age^2 - 2*c*Age + c^2
    # 用最小二乘拟合 Age_Centered_Sq - Age^2 = a + b * Age => c = -b / 2
    y_diff = age_sq - age**2
    X = np.column_stack([np.ones(len(age)), age])
    _, slope = np.linalg.lstsq(X, y_diff, rcond=None)[0]
    return float(-slope / 2.0)


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """输出因变量与核心建模字段的基础描述统计表。"""
    cols = ["Salary_2025_26", Y_COL, *FULL_TRADITIONAL_FEATURES]
    return df[cols].describe().T
