"""Stage 4.1：条件分位数回归与分位点间系数差的配对 Bootstrap 检验。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from .config import (
    CORE_FEATURES,
    FULL_TRADITIONAL_FEATURES,
    QR_BOOT_B,
    QR_BOOT_MAX_ITER,
    QR_BOOT_SEED,
    QR_QUANTILES,
    Y_COL,
)
from .stats_utils import build_design_df, fit_fgls_wls


@dataclass
class QuantileRegressionResult:
    """分位数回归全套输出对象。"""

    fits: dict[float, object]
    model_summary: pd.DataFrame
    coef_table: pd.DataFrame
    coef_wide: pd.DataFrame
    mean_vs_median: pd.DataFrame
    effect_table: pd.DataFrame
    bootstrap_diff: pd.DataFrame
    boot_valid: int
    boot_failed: int


def run_quantile_regression(
    df: pd.DataFrame,
    features: Sequence[str] = CORE_FEATURES,
    quantiles: Sequence[float] = QR_QUANTILES,
    boot_b: int = QR_BOOT_B,
    boot_seed: int = QR_BOOT_SEED,
    boot_max_iter: int = QR_BOOT_MAX_ITER,
    run_bootstrap: bool = True,
) -> QuantileRegressionResult:
    """在多个条件分位点拟合五变量分位数回归，并执行 0.25 vs 0.75 配对 Bootstrap。"""
    feat_list = list(features)
    X_qr = build_design_df(df, feat_list)
    y_qr = df[Y_COL].to_numpy(dtype=float)

    fits: dict[float, object] = {}
    model_rows = []
    coef_rows = []

    for tau in quantiles:
        fit = sm.QuantReg(y_qr, X_qr).fit(
            q=tau, max_iter=10000, p_tol=1e-8, vcov="robust"
        )
        fits[tau] = fit
        model_rows.append(
            {
                "quantile": tau,
                "n": len(y_qr),
                "pseudo_R2": float(fit.prsquared),
                "iterations": int(fit.iterations),
            }
        )
        ci = fit.conf_int()
        for var in feat_list:
            coef_rows.append(
                {
                    "quantile": tau,
                    "variable": var,
                    "coef": float(fit.params[var]),
                    "robust_se": float(fit.bse[var]),
                    "t": float(fit.tvalues[var]),
                    "p": float(fit.pvalues[var]),
                    "ci_low": float(ci.loc[var, 0]),
                    "ci_high": float(ci.loc[var, 1]),
                }
            )

    model_summary = pd.DataFrame(model_rows)
    coef_table = pd.DataFrame(coef_rows)
    coef_table["holm_p"] = multipletests(coef_table["p"].to_numpy(), method="holm")[1]

    coef_wide = coef_table.pivot(
        index="variable", columns="quantile", values="coef"
    ).reindex(feat_list)

    # 与 FGLS-WLS 条件均值系数对照（仅当包含中位数 tau=0.50 时计算）
    if 0.50 in fits:
        wls_base = fit_fgls_wls(df[feat_list], y_qr, df[FULL_TRADITIONAL_FEATURES])
        wls_series = pd.Series(wls_base.beta_wls, index=["Intercept"] + feat_list)
        qr_med = fits[0.50].params.rename({"const": "Intercept"})
        mean_vs_median = pd.DataFrame(
            {
                "FGLS_WLS_mean": wls_series,
                "QR_median": qr_med,
                "median_minus_mean": qr_med - wls_series,
            }
        )
    else:
        mean_vs_median = pd.DataFrame(
            columns=["FGLS_WLS_mean", "QR_median", "median_minus_mean"]
        )

    # 代表性变量变动对应的条件分位数百分比变化
    changes = {
        "Age": ("增加 1 岁", 1.0),
        "eFG%": ("提高 1 个百分点", 0.01),
        "avg_PTS": ("每分钟得分率增加 0.1", 0.1),
        "avg_TRB": ("每分钟篮板率增加 0.1", 0.1),
        "MPG": ("场均上场时间增加 5 分钟", 5.0),
    }
    effect_rows = []
    for var, (label, delta) in changes.items():
        if var not in feat_list:
            continue
        row: dict[str, object] = {"variable": var, "change": label}
        for tau in (0.25, 0.50, 0.75):
            if tau in fits:
                beta = float(fits[tau].params[var])
                row[f"tau_{tau:.2f}_pct"] = float(100.0 * (np.exp(beta * delta) - 1.0))
        effect_rows.append(row)
    effect_table = pd.DataFrame(effect_rows)

    # 配对非参数 Bootstrap：比较 tau=0.25 与 tau=0.75
    boot_valid = 0
    boot_failed = 0
    boot_rows = []
    if run_bootstrap and 0.25 in fits and 0.75 in fits:
        rng = np.random.default_rng(boot_seed)
        X_arr = X_qr.to_numpy(dtype=float)
        boot_params: dict[float, list[np.ndarray]] = {0.25: [], 0.75: []}

        for _ in range(boot_b):
            idx = rng.integers(0, len(y_qr), size=len(y_qr))
            X_b, y_b = X_arr[idx], y_qr[idx]
            cur = {}
            converged = True
            for tau in (0.25, 0.75):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    b_fit = sm.QuantReg(y_b, X_b).fit(
                        q=tau, max_iter=boot_max_iter, p_tol=1e-7, vcov="robust"
                    )
                if b_fit.iterations >= boot_max_iter:
                    converged = False
                    break
                cur[tau] = np.asarray(b_fit.params, dtype=float)
            if converged:
                boot_params[0.25].append(cur[0.25])
                boot_params[0.75].append(cur[0.75])
                boot_valid += 1
            else:
                boot_failed += 1

        arr_25 = np.asarray(boot_params[0.25])
        arr_75 = np.asarray(boot_params[0.75])
        col_names = list(X_qr.columns)
        for var in feat_list:
            cidx = col_names.index(var)
            delta_boot = arr_25[:, cidx] - arr_75[:, cidx]
            point_diff = float(fits[0.25].params[var] - fits[0.75].params[var])
            ci_lo, ci_hi = np.quantile(delta_boot, [0.025, 0.975])
            boot_rows.append(
                {
                    "variable": var,
                    "diff_q25_minus_q75": point_diff,
                    "boot_ci_low": float(ci_lo),
                    "boot_ci_high": float(ci_hi),
                    "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
                }
            )
    bootstrap_diff = pd.DataFrame(boot_rows)

    return QuantileRegressionResult(
        fits=fits,
        model_summary=model_summary,
        coef_table=coef_table,
        coef_wide=coef_wide,
        mean_vs_median=mean_vs_median,
        effect_table=effect_table,
        bootstrap_diff=bootstrap_diff,
        boot_valid=boot_valid,
        boot_failed=boot_failed,
    )
