"""Stage 4.3–4.4：XGBoost 折外预测、原生精确 TreeSHAP 归因与六模型统一对比。

直接使用 XGBoost 内置的精确 TreeSHAP（pred_contribs / pred_interactions），
不依赖外部 shap 包，且严格验证 SHAP 加法分解与交互张量行和恒等式。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import (
    CORE_FEATURES,
    N_REPEATS,
    N_SPLITS,
    RANDOM_SEED,
    XGB_NUM_ROUNDS,
    XGB_PARAMS,
    Y_COL,
)
from .cv import CVSplit, make_cv_splits
from .stats_utils import evaluate_predictions


@dataclass
class XGBoostSHAPResult:
    """XGBoost + TreeSHAP 全套结构化结果。"""

    oof_pred: np.ndarray  # (n_repeats, n)
    shap_values: np.ndarray  # (n_repeats, n, p)
    shap_base: np.ndarray  # (n_repeats, n)
    interaction_oof: np.ndarray  # (n_repeats, n, p+1, p+1)
    cv_per_repeat: pd.DataFrame
    six_model_comparison: pd.DataFrame | None
    global_importance: pd.DataFrame
    interaction_importance: pd.DataFrame
    case_players: pd.DataFrame
    case_attribution_detail: pd.DataFrame


def run_xgboost_shap(
    df: pd.DataFrame,
    splits: list[CVSplit] | None = None,
    stat_cv_per_repeat: pd.DataFrame | None = None,
    features: Sequence[str] = CORE_FEATURES,
    xgb_params: dict[str, object] | None = None,
    num_rounds: int = XGB_NUM_ROUNDS,
    compute_interactions: bool = True,
) -> XGBoostSHAPResult:
    """在统一重复交叉验证折上训练 XGBoost，计算折外预测、SHAP 主效应与交互归因。"""
    feat_list = list(features)
    X_ml = df[feat_list].to_numpy(dtype=float)
    y = df[Y_COL].to_numpy(dtype=float)
    n, p = X_ml.shape

    if splits is None:
        splits = make_cv_splits(n, n_splits=N_SPLITS, n_repeats=N_REPEATS, base_seed=RANDOM_SEED)
    n_repeats = max(s.repeat for s in splits)
    params = dict(XGB_PARAMS if xgb_params is None else xgb_params)

    xgb_oof = np.full((n_repeats, n), np.nan)
    shap_oof = np.full((n_repeats, n, p + 1), np.nan)
    inter_oof = np.full((n_repeats, n, p + 1, p + 1), np.nan)

    for sp in splits:
        r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx
        dtrain = xgb.DMatrix(X_ml[tr], label=y[tr])
        dtest = xgb.DMatrix(X_ml[te])
        booster = xgb.train(params, dtrain, num_boost_round=num_rounds)

        xgb_oof[r, te] = booster.predict(dtest)
        shap_oof[r, te] = booster.predict(dtest, pred_contribs=True, approx_contribs=False)
        if compute_interactions:
            inter_oof[r, te] = booster.predict(
                dtest, pred_interactions=True, approx_contribs=False
            )

    # 严格验证 SHAP 加法恒等式
    assert np.isfinite(xgb_oof).all() and np.isfinite(shap_oof).all()
    assert np.allclose(shap_oof.sum(axis=2), xgb_oof, atol=1e-4, rtol=1e-5)
    if compute_interactions:
        assert np.isfinite(inter_oof).all()
        assert np.allclose(inter_oof.sum(axis=-1), shap_oof, atol=2e-4, rtol=1e-5)
        assert np.allclose(inter_oof.sum(axis=(-1, -2)), xgb_oof, atol=2e-4, rtol=1e-5)

    # 样本外性能汇总
    xgb_cv = pd.DataFrame(
        [
            {"Model": "XGBoost", "Repeat": r + 1, **evaluate_predictions(y, xgb_oof[r])}
            for r in range(n_repeats)
        ]
    )
    six_model_summary = None
    if stat_cv_per_repeat is not None:
        cols = ["Model", "Repeat", "RMSE", "MAE", "R2"]
        combined = pd.concat([stat_cv_per_repeat[cols], xgb_cv[cols]], ignore_index=True)
        six_model_summary = (
            combined.groupby("Model")[["RMSE", "MAE", "R2"]].mean().sort_values("RMSE")
        )

    # 全局重要性（跨轮绝对平均）
    shap_vals = shap_oof[:, :, :-1]
    shap_base = shap_oof[:, :, -1]
    imp_by_rep = np.abs(shap_vals).mean(axis=1)
    global_imp = pd.DataFrame(
        {
            "Feature": feat_list,
            "Mean Absolute SHAP": imp_by_rep.mean(axis=0),
            "Across-repeat SD": imp_by_rep.std(axis=0, ddof=1),
        }
    )
    global_imp["Contribution Share"] = (
        global_imp["Mean Absolute SHAP"] / global_imp["Mean Absolute SHAP"].sum()
    )
    global_imp = global_imp.sort_values("Mean Absolute SHAP", ascending=False).reset_index(drop=True)

    # 全局两两交互重要性（非对角元素取绝对值均值，乘 2 还原对称总交互贡献）
    inter_rows = []
    if compute_interactions:
        pair_mat = inter_oof[:, :, :p, :p]
        for i in range(p):
            for j in range(i + 1, p):
                # 每一轮所有球员的 |phi_{ij} + phi_{ji}| 均值（对称阵即 2*|phi_{ij}|）
                pair_by_rep = np.abs(pair_mat[:, :, i, j] + pair_mat[:, :, j, i]).mean(axis=1)
                inter_rows.append(
                    {
                        "Feature 1": feat_list[i],
                        "Feature 2": feat_list[j],
                        "Mean Absolute Interaction": float(pair_by_rep.mean()),
                        "Across-repeat SD": float(pair_by_rep.std(ddof=1)),
                    }
                )
    inter_df = (
        pd.DataFrame(inter_rows)
        .sort_values("Mean Absolute Interaction", ascending=False)
        .reset_index(drop=True)
        if inter_rows
        else pd.DataFrame()
    )

    # 代表性个体案例（预测最准、最大正残差、最大负残差，按跨 10 轮平均折外预测）
    mean_pred = xgb_oof.mean(axis=0)
    mean_shap = shap_vals.mean(axis=0)
    mean_base = shap_base.mean(axis=0)
    residuals = y - mean_pred

    idx_closest = int(np.argmin(np.abs(residuals)))
    idx_pos = int(np.argmax(residuals))
    idx_neg = int(np.argmin(residuals))

    cases = [
        ("A | Closest prediction", idx_closest),
        ("B | Largest positive residual", idx_pos),
        ("C | Largest negative residual", idx_neg),
    ]
    case_rows = []
    detail_rows = []
    for label, idx in cases:
        player = str(df.iloc[idx]["Player"])
        case_rows.append(
            {
                "Case": label,
                "Player": player,
                "Index": idx,
                "Actual LogSalary": float(y[idx]),
                "Predicted LogSalary": float(mean_pred[idx]),
                "Base Value": float(mean_base[idx]),
                "Residual": float(residuals[idx]),
            }
        )
        for j, feat in enumerate(feat_list):
            detail_rows.append(
                {
                    "Case": label,
                    "Player": player,
                    "Feature": feat,
                    "Feature Value": float(X_ml[idx, j]),
                    "SHAP Contribution": float(mean_shap[idx, j]),
                }
            )

    return XGBoostSHAPResult(
        oof_pred=xgb_oof,
        shap_values=shap_vals,
        shap_base=shap_base,
        interaction_oof=inter_oof,
        cv_per_repeat=xgb_cv,
        six_model_comparison=six_model_summary,
        global_importance=global_imp,
        interaction_importance=inter_df,
        case_players=pd.DataFrame(case_rows),
        case_attribution_detail=pd.DataFrame(detail_rows),
    )
