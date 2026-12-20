"""Stage 3：高阶统计量增量信息检验。

回答核心衔接问题：在控制传统变量（5 变量基准 A / 9 变量参照 A2）之后，
十项高阶指标（B）是否提供了额外的薪资解释与折外预测信息？
包含四层递进检验：
  1. 跨组相关性（Pearson / Spearman）
  2. 辅助回归与 FWL 残差化（剥离传统变量线性解释部分）
  3. OLS + HC3 嵌套增量（ΔR²、偏 R²、联合 Wald χ²(10)、Holm 逐项校正与 VIF）
  4. 50 折配对样本外验证（OLS 与统一九变量权重 FGLS-WLS 双口径复核）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .config import (
    ADVANCED_FEATURES,
    ALPHA,
    CORE_FEATURES,
    FULL_TRADITIONAL_FEATURES,
    N_REPEATS,
    N_SPLITS,
    RANDOM_SEED,
    Y_COL,
)
from .cv import make_cv_splits
from .stats_utils import (
    build_design_df,
    compute_vif_table,
    estimate_fgls_weights,
    evaluate_predictions,
    wald_block_test,
)


@dataclass
class IncrementalTestResult:
    """Stage 3 增量信息检验的全部输出表与中间对象。"""

    correlations: dict[str, pd.DataFrame]
    auxiliary_overlap: pd.DataFrame
    ols_fit_table: pd.DataFrame
    ols_incremental_tests: pd.DataFrame
    coef_C_advanced: pd.DataFrame
    coef_C2_advanced: pd.DataFrame
    combined_vif: pd.DataFrame
    cv_ols_repeat: pd.DataFrame
    cv_ols_paired_5: pd.DataFrame
    cv_ols_paired_9: pd.DataFrame
    cv_ols_summary: pd.DataFrame
    wls_fit_table: pd.DataFrame
    wls_incremental_tests: pd.DataFrame
    coef_C_wls_advanced: pd.DataFrame
    cv_wls_paired_5: pd.DataFrame
    cv_wls_paired_9: pd.DataFrame


def _fit_ols_hc3(y: np.ndarray, X: pd.DataFrame):
    return sm.OLS(y, X).fit(cov_type="HC3")


def _incremental_row(
    null_r2: float, full_r2: float, null_sse: float, full_sse: float, full_fit
) -> dict[str, float | int | str]:
    stat, dof, p_val = wald_block_test(full_fit, ADVANCED_FEATURES)
    delta_r2 = full_r2 - null_r2
    partial_r2 = (null_sse - full_sse) / null_sse
    return {
        "delta_R2": float(delta_r2),
        "partial_R2": float(partial_r2),
        "Wald_chi2": stat,
        "df": dof,
        "p": p_val,
        "decision_5pct": "拒绝 H0" if p_val < ALPHA else "未拒绝 H0",
    }


def _advanced_coef_table(fit, base_fields: list[str], data: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """提取合并模型中高阶指标的 HC3 系数、95% CI、Holm 校正 p 值与单变量剔除 R2 损失。"""
    full_fields = base_fields + ADVANCED_FEATURES
    ci = fit.conf_int()
    p_vals = fit.pvalues.loc[ADVANCED_FEATURES].to_numpy(dtype=float)
    holm_p = multipletests(p_vals, method="holm")[1]

    rows = []
    for idx, col in enumerate(ADVANCED_FEATURES):
        reduced_fields = [f for f in full_fields if f != col]
        reduced_fit = _fit_ols_hc3(y, build_design_df(data, reduced_fields))
        rows.append(
            {
                "variable": col,
                "coef": float(fit.params[col]),
                "HC3_SE": float(fit.bse[col]),
                "z": float(fit.tvalues[col]),
                "p": float(p_vals[idx]),
                "Holm_p": float(holm_p[idx]),
                "ci_low": float(ci.loc[col, 0]),
                "ci_high": float(ci.loc[col, 1]),
                "drop_R2_loss": float(fit.rsquared - reduced_fit.rsquared),
            }
        )
    return pd.DataFrame(rows)


def _advanced_coef_table_wls(fit_wls) -> pd.DataFrame:
    """提取统一权重 FGLS-WLS 合并模型 C 中高阶指标的 HC3 系数、95% CI 与 Holm 校正 p 值。"""
    ci = fit_wls.conf_int()
    p_vals = fit_wls.pvalues.loc[ADVANCED_FEATURES].to_numpy(dtype=float)
    holm_p = multipletests(p_vals, method="holm")[1]

    rows = []
    for idx, col in enumerate(ADVANCED_FEATURES):
        rows.append(
            {
                "variable": col,
                "coef": float(fit_wls.params[col]),
                "HC3_SE": float(fit_wls.bse[col]),
                "z": float(fit_wls.tvalues[col]),
                "p": float(p_vals[idx]),
                "Holm_p": float(holm_p[idx]),
                "ci_low": float(ci.loc[col, 0]),
                "ci_high": float(ci.loc[col, 1]),
            }
        )
    return pd.DataFrame(rows)


def _run_paired_cv(
    df: pd.DataFrame,
    y: np.ndarray,
    specs: dict[str, list[str]],
    weighted: bool,
    n_splits: int,
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    """按统一 50 折划分计算各嵌套规格的每轮拼接折外指标。"""
    splits = make_cv_splits(
        len(df), n_splits=n_splits, n_repeats=n_repeats, base_seed=seed, seed_offset=0
    )
    matrices = {m: build_design_df(df, f).to_numpy(dtype=float) for m, f in specs.items()}
    X_var = df[FULL_TRADITIONAL_FEATURES]

    oof = {m: np.full((n_repeats, len(df)), np.nan) for m in specs}
    for sp in splits:
        tr, te, r = sp.train_idx, sp.test_idx, sp.repeat - 1
        sqrt_w = (
            np.sqrt(estimate_fgls_weights(X_var.iloc[tr], y[tr]).weights)
            if weighted
            else np.ones(len(tr), dtype=float)
        )
        for m, X_mat in matrices.items():
            beta = np.linalg.lstsq(X_mat[tr] * sqrt_w[:, None], y[tr] * sqrt_w, rcond=None)[0]
            oof[m][r, te] = X_mat[te] @ beta

    rows = []
    for r in range(n_repeats):
        for m in specs:
            rows.append({"repeat": r + 1, "model": m, **evaluate_predictions(y, oof[m][r])})
    return pd.DataFrame(rows).set_index(["repeat", "model"])


def _summarize_paired_diff(repeat_df: pd.DataFrame, base: str, full: str) -> pd.DataFrame:
    """对同一轮次求 (full - base) 的配对折外指标差值汇总。"""
    a = repeat_df.xs(base, level="model")
    c = repeat_df.xs(full, level="model")
    diff = c - a
    rows = []
    for metric in ("RMSE", "MAE", "R2"):
        improved = diff[metric] < 0 if metric != "R2" else diff[metric] > 0
        rows.append(
            {
                "metric": metric,
                f"{base}_mean": float(a[metric].mean()),
                f"{full}_mean": float(c[metric].mean()),
                "diff_mean": float(diff[metric].mean()),
                "diff_std": float(diff[metric].std(ddof=1)),
                "diff_min": float(diff[metric].min()),
                "diff_max": float(diff[metric].max()),
                "improved_repeats": int(improved.sum()),
            }
        )
    return pd.DataFrame(rows)


def run_incremental_test(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    seed: int = RANDOM_SEED,
) -> IncrementalTestResult:
    """运行 Stage 3 全部高阶统计量增量信息检验。"""
    y = df[Y_COL].to_numpy(dtype=float)
    t5 = list(CORE_FEATURES)
    t9 = list(FULL_TRADITIONAL_FEATURES)
    h = list(ADVANCED_FEATURES)

    specs = {
        "A": t5,
        "B": h,
        "C": t5 + h,
        "A2": t9,
        "C2": t9 + h,
    }

    # 1. 跨组相关矩阵
    all_vars = t9 + h
    correlations = {
        "Pearson": df[all_vars].corr(method="pearson"),
        "Spearman": df[all_vars].corr(method="spearman"),
    }

    # 2. 辅助回归（信息重叠度 R²_j）与 FWL 残差化验证
    X_t5 = build_design_df(df, t5)
    X_t9 = build_design_df(df, t9)
    aux_rows = []
    u5_dict = {}
    for col in h:
        f5 = _fit_ols_hc3(df[col].to_numpy(float), X_t5)
        f9 = _fit_ols_hc3(df[col].to_numpy(float), X_t9)
        u5_dict[col] = np.asarray(f5.resid, dtype=float)
        aux_rows.append(
            {
                "variable": col,
                "R2_on_T5": float(f5.rsquared),
                "residual_share_T5": float(1.0 - f5.rsquared),
                "R2_on_T9": float(f9.rsquared),
                "residual_share_T9": float(1.0 - f9.rsquared),
            }
        )
    aux_overlap = pd.DataFrame(aux_rows)

    # 3. OLS + HC3 嵌套增量与联合 Wald 检验
    ols_fits = {k: _fit_ols_hc3(y, build_design_df(df, f)) for k, f in specs.items()}
    fit_rows = []
    for k, fit in ols_fits.items():
        met = evaluate_predictions(y, np.asarray(fit.fittedvalues))
        fit_rows.append(
            {
                "model": k,
                "k": int(fit.df_model),
                "R2": met["R2"],
                "adj_R2": float(fit.rsquared_adj),
                "RMSE": met["RMSE"],
                "MAE": met["MAE"],
                "AIC": float(fit.aic),
                "BIC": float(fit.bic),
            }
        )
    ols_fit_table = pd.DataFrame(fit_rows).set_index("model")

    ols_incr = pd.DataFrame(
        [
            _incremental_row(
                ols_fits["A"].rsquared,
                ols_fits["C"].rsquared,
                ols_fits["A"].ssr,
                ols_fits["C"].ssr,
                ols_fits["C"],
            ),
            _incremental_row(
                ols_fits["A2"].rsquared,
                ols_fits["C2"].rsquared,
                ols_fits["A2"].ssr,
                ols_fits["C2"].ssr,
                ols_fits["C2"],
            ),
        ],
        index=["A -> C", "A2 -> C2"],
    )

    # 验证 FWL 等价性：用正交残差矩阵 U 回归的高阶系数与完整模型 C 完全一致
    u5_df = pd.DataFrame(u5_dict, index=df.index)
    fwl_fit = _fit_ols_hc3(y, pd.concat([X_t5, u5_df], axis=1))
    np.testing.assert_allclose(
        fwl_fit.params.loc[h].to_numpy(),
        ols_fits["C"].params.loc[h].to_numpy(),
        atol=1e-10,
    )

    coef_C = _advanced_coef_table(ols_fits["C"], t5, df, y)
    coef_C2 = _advanced_coef_table(ols_fits["C2"], t9, df, y)

    vif_c = compute_vif_table(df, specs["C"]).rename(columns={"VIF": "VIF_C"})
    vif_c2 = compute_vif_table(df, specs["C2"]).rename(columns={"VIF": "VIF_C2"})
    combined_vif = vif_c2.merge(vif_c, on="variable", how="left")

    # 4. 50 折配对折外验证（OLS 口径）
    cv_ols_repeat = _run_paired_cv(df, y, specs, False, n_splits, n_repeats, seed)
    cv_ols_paired_5 = _summarize_paired_diff(cv_ols_repeat, "A", "C")
    cv_ols_paired_9 = _summarize_paired_diff(cv_ols_repeat, "A2", "C2")
    cv_ols_summary = cv_ols_repeat.groupby("model")[["RMSE", "MAE", "R2"]].mean().loc[list(specs)]

    # 5. 统一九变量权重的 FGLS-WLS 补充复核
    wls_specs = {m: specs[m] for m in ("A", "C", "A2", "C2")}
    common_w = estimate_fgls_weights(df[t9], y).weights
    sqrt_w = np.sqrt(common_w)
    w_tss = float(np.dot(common_w, (y - np.average(y, weights=common_w)) ** 2))

    wls_hc3 = {}
    wls_rows = []
    for m, fields in wls_specs.items():
        X_m = build_design_df(df, fields)
        fit_w = _fit_ols_hc3(y * sqrt_w, X_m.mul(sqrt_w, axis=0))
        wls_hc3[m] = fit_w
        pred = (X_m @ fit_w.params).to_numpy(dtype=float)
        unw = evaluate_predictions(y, pred)
        w_r2 = 1.0 - float(fit_w.ssr) / w_tss
        wls_rows.append(
            {
                "model": m,
                "weighted_R2": w_r2,
                "weighted_SSE": float(fit_w.ssr),
                "unweighted_RMSE": unw["RMSE"],
                "unweighted_MAE": unw["MAE"],
                "unweighted_R2": unw["R2"],
            }
        )
    wls_fit_table = pd.DataFrame(wls_rows).set_index("model")
    wls_incr = pd.DataFrame(
        [
            _incremental_row(
                wls_fit_table.loc["A", "weighted_R2"],
                wls_fit_table.loc["C", "weighted_R2"],
                wls_fit_table.loc["A", "weighted_SSE"],
                wls_fit_table.loc["C", "weighted_SSE"],
                wls_hc3["C"],
            ),
            _incremental_row(
                wls_fit_table.loc["A2", "weighted_R2"],
                wls_fit_table.loc["C2", "weighted_R2"],
                wls_fit_table.loc["A2", "weighted_SSE"],
                wls_fit_table.loc["C2", "weighted_SSE"],
                wls_hc3["C2"],
            ),
        ],
        index=["A -> C", "A2 -> C2"],
    )
    coef_C_wls = _advanced_coef_table_wls(wls_hc3["C"])

    cv_wls_repeat = _run_paired_cv(df, y, wls_specs, True, n_splits, n_repeats, seed)
    cv_wls_paired_5 = _summarize_paired_diff(cv_wls_repeat, "A", "C")
    cv_wls_paired_9 = _summarize_paired_diff(cv_wls_repeat, "A2", "C2")

    return IncrementalTestResult(
        correlations=correlations,
        auxiliary_overlap=aux_overlap,
        ols_fit_table=ols_fit_table,
        ols_incremental_tests=ols_incr,
        coef_C_advanced=coef_C,
        coef_C2_advanced=coef_C2,
        combined_vif=combined_vif,
        cv_ols_repeat=cv_ols_repeat,
        cv_ols_paired_5=cv_ols_paired_5,
        cv_ols_paired_9=cv_ols_paired_9,
        cv_ols_summary=cv_ols_summary,
        wls_fit_table=wls_fit_table,
        wls_incremental_tests=wls_incr,
        coef_C_wls_advanced=coef_C_wls,
        cv_wls_paired_5=cv_wls_paired_5,
        cv_wls_paired_9=cv_wls_paired_9,
    )
