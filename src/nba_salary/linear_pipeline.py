"""通用线性回归九步流水线（统一驱动 Stage 2a 传统统计量回归与 Stage 2b 高阶统计量回归）。

执行流程：
  Step 1-2: 全变量初始 OLS
  Step 3:   异方差（BP/Spearman/GQ）与 VIF 诊断
  Step 4:   FGLS 辅助方差权重估计 + 全变量 WLS(HC3) + 异方差复检
  Step 5:   冻结权重下的七种变量筛选
  Step 6:   去重候选模型的统一系数与诊断比较
  Step 7:   重复 10 次 5 折交叉验证（折内独立重估方差权重）
  Step 8:   确定并解释最终模型（BIC 最优组合）
  Step 9:   异常值、影响点诊断与前 5 高 Cook's D 球员单点移除敏感性
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .config import (
    ADVANCED_CANDIDATES,
    ADVANCED_SEED,
    FULL_TRADITIONAL_FEATURES,
    N_REPEATS,
    N_SPLITS,
    RANDOM_SEED,
    Y_COL,
)
from .cv import make_cv_splits, run_point_cv, summarize_oof_point
from .selection import SelectionResult, run_seven_method_selection
from .stats_utils import (
    FGLSWeightModel,
    compute_fit_metrics,
    compute_influence_diagnostics,
    compute_vif_table,
    estimate_fgls_weights,
    extract_coef_table,
    fit_fgls_wls,
    fit_linear_model,
    run_hc3_reset_test,
    run_heteroskedasticity_diagnostics,
)


@dataclass(frozen=True)
class LinearPipelineConfig:
    """线性回归路径参数配置。"""

    name: str
    candidate_features: tuple[str, ...]
    cv_seed: int
    cv_seed_offset: int
    enforce_hierarchy: bool
    ic_mode: str  # "loglik"（标准对数似然口径，2a/2b 统一使用）或 "rss"
    lasso_mode: str  # "lassocv" (2a) 或 "inner_weighted" (2b)
    candidate_ic_mode: str = "loglik"  # 候选模型统一采用对数似然口径计算 AIC/BIC
    include_full_in_cv: bool = False
    full_wls_use_t_hc3: bool = True  # 全变量 WLS(HC3) 采用自由度校正的 t 分布推断
    use_t_hc3: bool = True  # 候选模型与最终模型 WLS(HC3) 推断分布（2a 采用渐近 z，2b 采用有限样本 t）
    effect_steps: tuple[tuple[str, str, float], ...] = ()  # 最终模型代表性步长 (var, label, delta)


STAGE_2A_CONFIG = LinearPipelineConfig(
    name="Stage2A_传统统计量回归",
    candidate_features=tuple(FULL_TRADITIONAL_FEATURES),
    cv_seed=RANDOM_SEED,
    cv_seed_offset=1,
    enforce_hierarchy=False,
    ic_mode="loglik",
    lasso_mode="lassocv",
    candidate_ic_mode="loglik",
    include_full_in_cv=False,
    full_wls_use_t_hc3=True,
    use_t_hc3=False,
    effect_steps=(
        ("Age", "+1 岁", 1.0),
        ("eFG%", "+1 个百分点 (+0.01)", 0.01),
        ("avg_PTS", "+0.1 分/分钟", 0.1),
        ("avg_TRB", "+0.1 篮板/分钟", 0.1),
        ("MPG", "+1 分钟", 1.0),
    ),
)

STAGE_2B_CONFIG = LinearPipelineConfig(
    name="Stage2B_高阶统计量回归",
    candidate_features=tuple(ADVANCED_CANDIDATES),
    cv_seed=ADVANCED_SEED,
    cv_seed_offset=0,
    enforce_hierarchy=True,
    ic_mode="loglik",
    lasso_mode="inner_weighted",
    candidate_ic_mode="loglik",
    include_full_in_cv=True,
    full_wls_use_t_hc3=True,
    use_t_hc3=True,
)


@dataclass
class LinearPipelineResult:
    """线性回归九步流水线的完整结构化输出。"""

    config: LinearPipelineConfig
    full_ols_fit: object
    full_ols_coef: pd.DataFrame
    full_ols_metrics: dict[str, float | int]
    full_ols_diag: dict[str, float | int]
    full_ols_vif: pd.DataFrame
    weight_model: FGLSWeightModel
    full_wls_fit: object
    full_wls_coef: pd.DataFrame
    full_wls_metrics: dict[str, float | int]
    full_wls_diag: dict[str, float | int]
    selection: SelectionResult
    candidate_summary: pd.DataFrame
    candidate_coefs: dict[str, pd.DataFrame]
    cv_per_repeat: pd.DataFrame
    cv_summary: pd.DataFrame
    cv_oof: dict[str, np.ndarray]
    final_model_id: str
    final_features: list[str]
    final_wls_fit: object
    final_coef: pd.DataFrame
    final_effect_pct: pd.DataFrame
    final_reset_test: dict[str, float | int]
    influence_table: pd.DataFrame
    influence_summary: dict[str, float | int]
    sensitivity_summary: pd.DataFrame
    sensitivity_detail: pd.DataFrame


def _run_leave_one_out_sensitivity(
    df: pd.DataFrame,
    y: np.ndarray,
    full_features: Sequence[str],
    final_features: Sequence[str],
    full_weights: np.ndarray,
    base_coef: pd.Series,
    top_rows: pd.DataFrame,
    use_t_hc3: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对 Cook's D 最大的前 5 名球员分别执行固定权重与重估权重的单点移除敏感性测试。"""
    detail_rows = []
    summary_rows = []

    for _, player_row in top_rows.iterrows():
        drop_idx = int(player_row["row"])
        player_name = str(player_row["Player"])
        mask = np.ones(len(df), dtype=bool)
        mask[drop_idx] = False
        sub_df = df.loc[mask].reset_index(drop=True)
        sub_y = y[mask]

        for strategy in ("固定权重", "重新估计权重"):
            if strategy == "固定权重":
                w_sub = full_weights[mask]
                w_sub = w_sub / np.mean(w_sub)
            else:
                w_sub = estimate_fgls_weights(sub_df[list(full_features)], sub_y).weights

            fit_sub = fit_linear_model(
                sub_df, sub_y, final_features, weights=w_sub, robust=True, use_t=use_t_hc3
            )
            rel_changes = []
            for var in fit_sub.model.exog_names:
                orig_val = float(base_coef[var])
                new_val = float(fit_sub.params[var])
                rel = abs(new_val - orig_val) / abs(orig_val) if abs(orig_val) >= 1e-12 else np.nan
                if var != "const":
                    rel_changes.append(rel)
                detail_rows.append(
                    {
                        "removed_Player": player_name,
                        "strategy": strategy,
                        "variable": var,
                        "original_coef": orig_val,
                        "coef": new_val,
                        "p": float(fit_sub.pvalues[var]),
                        "abs_change": abs(new_val - orig_val),
                        "rel_change": rel,
                    }
                )
            summary_rows.append(
                {
                    "removed_Player": player_name,
                    "strategy": strategy,
                    "max_slope_rel_change": float(np.nanmax(rel_changes)),
                    "all_signs_preserved": bool(
                        all(
                            np.sign(fit_sub.params[v]) == np.sign(base_coef[v])
                            for v in final_features
                        )
                    ),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def run_linear_pipeline(
    df: pd.DataFrame,
    config: LinearPipelineConfig,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
) -> LinearPipelineResult:
    """运行完整的线性回归九步流水线（支持 Stage 2a 与 Stage 2b）。"""
    y = df[Y_COL].to_numpy(dtype=float)
    features = list(config.candidate_features)
    ones = np.ones(len(df), dtype=float)

    # 1-3. 全变量 OLS 与诊断
    full_ols = fit_linear_model(df, y, features)
    full_ols_coef = extract_coef_table(full_ols, "OLS conventional t")
    full_ols_metrics = compute_fit_metrics(full_ols, y, ones, ic_mode=config.ic_mode)
    full_ols_diag = run_heteroskedasticity_diagnostics(df, y, features, full_ols, ones)
    full_ols_vif = compute_vif_table(df, features)

    # 4. FGLS 方差权重估计 + 全变量 WLS + 复检
    weight_model = estimate_fgls_weights(df[features], y)
    weights = weight_model.weights
    full_wls = fit_linear_model(
        df, y, features, weights=weights, robust=True, use_t=config.full_wls_use_t_hc3
    )
    full_inf_label = "WLS HC3 t" if config.full_wls_use_t_hc3 else "WLS HC3 z"
    inf_label = "WLS HC3 t" if config.use_t_hc3 else "WLS HC3 z"
    full_wls_coef = extract_coef_table(full_wls, full_inf_label)
    full_wls_metrics = compute_fit_metrics(full_wls, y, weights, ic_mode=config.candidate_ic_mode)
    full_wls_diag = run_heteroskedasticity_diagnostics(df, y, features, full_wls, weights)

    # 5. 冻结权重下的七种变量筛选
    selection = run_seven_method_selection(
        df,
        y,
        features,
        weights,
        seed=config.cv_seed,
        enforce_hierarchy=config.enforce_hierarchy,
        ic_mode=config.ic_mode,
        lasso_mode=config.lasso_mode,
    )

    # 6. 统一比较去重后的候选模型
    cv_models = dict(selection.unique_candidates)
    if config.include_full_in_cv and tuple(features) not in {tuple(v) for v in cv_models.values()}:
        cv_models["Full12"] = features

    cand_rows = []
    cand_coefs: dict[str, pd.DataFrame] = {}
    for model_id, fields in cv_models.items():
        fit_c = fit_linear_model(
            df, y, fields, weights=weights, robust=True, use_t=config.use_t_hc3
        )
        met_c = compute_fit_metrics(fit_c, y, weights, ic_mode=config.candidate_ic_mode)
        diag_c = run_heteroskedasticity_diagnostics(df, y, fields, fit_c, weights)
        supporting = [
            m for m, f in selection.selected_by_method.items() if list(f) == list(fields)
        ]
        cand_rows.append(
            {
                "model": model_id,
                "variables": " + ".join(fields),
                "methods": "、".join(supporting) if supporting else "全模型参照",
                **met_c,
                "BP_p": diag_c["BP_p"],
                "Spearman_p": diag_c["Spearman_p"],
                "Spearman_bonf_min_p": diag_c["Spearman_bonf_min_p"],
                "max_VIF": diag_c["max_VIF"],
            }
        )
        cand_coefs[model_id] = extract_coef_table(fit_c, inf_label)
    candidate_summary = pd.DataFrame(cand_rows)

    # 7. 重复 10 次 5 折交叉验证（每折仅用训练集估计完整辅助方差权重）
    splits = make_cv_splits(
        len(df),
        n_splits=n_splits,
        n_repeats=n_repeats,
        base_seed=config.cv_seed,
        seed_offset=config.cv_seed_offset,
    )
    X_aux_full = df[features]

    def _fold_fit_predict(tr: np.ndarray, te: np.ndarray) -> dict[str, np.ndarray]:
        w_tr = estimate_fgls_weights(X_aux_full.iloc[tr], y[tr]).weights
        sqrt_w = np.sqrt(w_tr)
        preds = {}
        for mid, fields in cv_models.items():
            X_tr = np.column_stack([np.ones(len(tr)), df[fields].iloc[tr].to_numpy(float)])
            X_te = np.column_stack([np.ones(len(te)), df[fields].iloc[te].to_numpy(float)])
            beta = np.linalg.lstsq(X_tr * sqrt_w[:, None], y[tr] * sqrt_w, rcond=None)[0]
            preds[mid] = X_te @ beta
        return preds

    cv_oof = run_point_cv(y, splits, _fold_fit_predict, list(cv_models.keys()))
    cv_per_repeat, cv_summary = summarize_oof_point(y, cv_oof)

    # 8. 确定最终模型（BIC 最优组合）
    bic_fields = list(selection.selected_by_method["全子集_BIC"])
    final_id = next(mid for mid, f in selection.unique_candidates.items() if f == bic_fields)
    final_wls = fit_linear_model(
        df, y, bic_fields, weights=weights, robust=True, use_t=config.use_t_hc3
    )
    final_coef = extract_coef_table(final_wls, inf_label)

    # 计算百分比效应 100*(exp(beta*delta)-1)
    slope_df = final_coef[final_coef["variable"] != "const"].copy()
    step_map = {var: (lbl, float(delta)) for var, lbl, delta in config.effect_steps}
    step_labels = [step_map.get(v, ("+1 原始单位", 1.0))[0] for v in slope_df["variable"]]
    deltas = np.array([step_map.get(v, ("+1 原始单位", 1.0))[1] for v in slope_df["variable"]], dtype=float)
    final_effect_pct = pd.DataFrame(
        {
            "variable": slope_df["variable"].to_numpy(),
            "step_label": step_labels,
            "step_size": deltas,
            "coef": slope_df["coef"].to_numpy(),
            "pct_change_per_step": 100.0 * (np.exp(slope_df["coef"].to_numpy() * deltas) - 1.0),
            "ci_low_pct": 100.0 * (np.exp(slope_df["ci_low"].to_numpy() * deltas) - 1.0),
            "ci_high_pct": 100.0 * (np.exp(slope_df["ci_high"].to_numpy() * deltas) - 1.0),
            "p": slope_df["p"].to_numpy(),
        }
    )

    # 8.5 固定权重下的 HC3 Ramsey RESET 检验
    final_reset_test = run_hc3_reset_test(
        df, y, bic_fields, weights, np.asarray(final_wls.fittedvalues, dtype=float)
    )

    # 9. 异常值、影响点与前 5 高 Cook's D 单点移除敏感性
    infl_table, infl_summary = compute_influence_diagnostics(df, y, bic_fields, weights)
    top5 = infl_table.sort_values("Cooks_D", ascending=False).head(5)
    base_coef_series = pd.Series(
        np.asarray(final_wls.params, dtype=float), index=final_wls.model.exog_names
    )
    sens_summary, sens_detail = _run_leave_one_out_sensitivity(
        df=df,
        y=y,
        full_features=features,
        final_features=bic_fields,
        full_weights=weights,
        base_coef=base_coef_series,
        top_rows=top5,
        use_t_hc3=config.use_t_hc3,
    )

    return LinearPipelineResult(
        config=config,
        full_ols_fit=full_ols,
        full_ols_coef=full_ols_coef,
        full_ols_metrics=full_ols_metrics,
        full_ols_diag=full_ols_diag,
        full_ols_vif=full_ols_vif,
        weight_model=weight_model,
        full_wls_fit=full_wls,
        full_wls_coef=full_wls_coef,
        full_wls_metrics=full_wls_metrics,
        full_wls_diag=full_wls_diag,
        selection=selection,
        candidate_summary=candidate_summary,
        candidate_coefs=cand_coefs,
        cv_per_repeat=cv_per_repeat,
        cv_summary=cv_summary,
        cv_oof=cv_oof,
        final_model_id=final_id,
        final_features=bic_fields,
        final_wls_fit=final_wls,
        final_coef=final_coef,
        final_effect_pct=final_effect_pct,
        final_reset_test=final_reset_test,
        influence_table=infl_table,
        influence_summary=infl_summary,
        sensitivity_summary=sens_summary,
        sensitivity_detail=sens_detail,
    )
