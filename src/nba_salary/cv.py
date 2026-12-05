"""统一重复 K 折交叉验证引擎。

按全项目一致口径生成 (n_repeats × n_splits) 划分：
每轮将全部样本的折外预测（OOF）拼接回完整向量，再按轮次计算 RMSE / MAE / R2
（以及可选的概率分布指标 NLL / Coverage90 / Width90），最后汇总各轮均值与划分标准差。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import N_REPEATS, N_SPLITS, RANDOM_SEED
from .stats_utils import evaluate_distribution, evaluate_predictions


@dataclass(frozen=True)
class CVSplit:
    repeat: int  # 1-based repeat index
    fold: int  # 1-based fold index
    train_idx: np.ndarray
    test_idx: np.ndarray


def make_cv_splits(
    n_samples: int,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    base_seed: int = RANDOM_SEED,
    seed_offset: int = 1,
) -> list[CVSplit]:
    """构造可复现的重复 K 折索引列表（每轮随机种子为 base_seed + seed_offset + r）。"""
    splits: list[CVSplit] = []
    indices = np.arange(n_samples)
    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=base_seed + seed_offset + r)
        for k, (tr, te) in enumerate(kf.split(indices), start=1):
            splits.append(CVSplit(repeat=r + 1, fold=k, train_idx=tr, test_idx=te))
    return splits


def summarize_oof_point(
    y: np.ndarray,
    oof_by_model: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """汇总各模型的逐轮折外点预测指标与跨轮均值/标准差。"""
    rows = []
    for model_name, oof_mat in oof_by_model.items():
        if not np.isfinite(oof_mat).all():
            raise ValueError(f"模型 {model_name} 的 OOF 预测存在非有限值。")
        for r in range(oof_mat.shape[0]):
            rows.append(
                {
                    "Model": model_name,
                    "Repeat": r + 1,
                    **evaluate_predictions(y, oof_mat[r]),
                }
            )
    per_repeat = pd.DataFrame(rows)
    order = list(oof_by_model.keys())
    summary = (
        per_repeat.groupby("Model")[["RMSE", "MAE", "R2"]]
        .agg(["mean", "std"])
        .loc[order]
    )
    return per_repeat, summary


def summarize_oof_distribution(
    y: np.ndarray,
    oof_mu: dict[str, np.ndarray],
    oof_sigma: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """汇总各模型的逐轮分布折外指标（RMSE/MAE/R2/NLL/Coverage90/Width90）均值与标准差。"""
    metrics = ["RMSE", "MAE", "R2", "NLL", "Coverage90", "Width90"]
    rows = []
    for model_name, mu_mat in oof_mu.items():
        sigma_mat = oof_sigma[model_name]
        if not (np.isfinite(mu_mat).all() and np.isfinite(sigma_mat).all() and (sigma_mat > 0).all()):
            raise ValueError(f"模型 {model_name} 的分布 OOF 预测存在非法值。")
        for r in range(mu_mat.shape[0]):
            rows.append(
                {
                    "Model": model_name,
                    "Repeat": r + 1,
                    **evaluate_distribution(y, mu_mat[r], sigma_mat[r]),
                }
            )
    per_repeat = pd.DataFrame(rows)
    order = list(oof_mu.keys())
    mean_df = per_repeat.groupby("Model")[metrics].mean().loc[order]
    std_df = per_repeat.groupby("Model")[metrics].std().loc[order]
    return per_repeat, mean_df, std_df


def run_point_cv(
    y: np.ndarray,
    splits: list[CVSplit],
    fit_predict_fn: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]],
    model_names: list[str],
) -> dict[str, np.ndarray]:
    """通用点预测重复交叉验证执行器，返回 {model: shape(n_repeats, n)} 的 OOF 数组。"""
    n_repeats = max(s.repeat for s in splits)
    n = len(y)
    oof = {name: np.full((n_repeats, n), np.nan) for name in model_names}
    for sp in splits:
        preds = fit_predict_fn(sp.train_idx, sp.test_idx)
        for name in model_names:
            oof[name][sp.repeat - 1, sp.test_idx] = preds[name]
    return oof
