"""Stage 4.5：四项灵敏度分析与稳健性检验。

包含四组对照实验：
  (a) 极端薪资观测：各训练折按 [2.5%, 97.5%] 截尾，验证折完整（6 模型 + 分位数）
  (b) 年龄函数形式：加入 Age_Centered_Sq（OLS / FGLS-WLS / 分位数）
  (c) 样条自由度：扫描 df = 2, 3, 4, 5（GAM & GAMLSS）
  (d) XGBoost 树深度：扫描 max_depth = 1, 2, 3 及 SHAP 排序稳定性
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import xgboost as xgb

from .config import (
    CORE_FEATURES,
    FULL_TRADITIONAL_FEATURES,
    QR_QUANTILES,
    SPLINE_DF,
    XGB_NUM_ROUNDS,
    XGB_PARAMS,
    Y_COL,
)
from .cv import CVSplit
from .nonlinear import NonlinearStageResult, fit_gam_gamlss, predict_gam_gamlss
from .quantile import QuantileRegressionResult
from .stats_utils import (
    add_intercept,
    build_design_df,
    evaluate_distribution,
    evaluate_predictions,
    fit_fgls_wls,
)
from .tree_shap import XGBoostSHAPResult


@dataclass
class RobustnessResult:
    """Stage 4.5 四项灵敏度检验的结构化汇总结果。"""

    avg_trimmed_per_fold: float
    sample_trim_summary: pd.DataFrame
    qr_trim_comparison: pd.DataFrame
    age2_cv_summary: pd.DataFrame
    qr_age2_comparison: pd.DataFrame
    spline_df_summary: pd.DataFrame
    xgb_depth_summary: pd.DataFrame
    xgb_depth_ranks: pd.DataFrame
    xgb_rank_corr: pd.DataFrame


def _run_trimming_sensitivity(
    df: pd.DataFrame,
    y: np.ndarray,
    splits: list[CVSplit],
    nonlinear_res: NonlinearStageResult,
    xgb_res: XGBoostSHAPResult,
    qr_res: QuantileRegressionResult,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """(a) 训练折 2.5%/97.5% 截尾敏感性检验。"""
    X_core = df[CORE_FEATURES]
    X_full = df[FULL_TRADITIONAL_FEATURES]
    n_repeats = max(s.repeat for s in splits)
    n = len(y)
    models = ["OLS", "FGLS-WLS", "GAM", "GAMLSS", "GAMLSS-Score", "XGBoost"]
    trimmed_oof = {m: np.full((n_repeats, n), np.nan) for m in models}
    trim_counts = []

    for sp in splits:
        r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx
        lo, hi = np.quantile(y[tr], [0.025, 0.975])
        tr_keep = tr[(y[tr] >= lo) & (y[tr] <= hi)]
        trim_counts.append(len(tr) - len(tr_keep))

        # OLS
        A_tr = add_intercept(X_core.iloc[tr_keep])
        A_te = add_intercept(X_core.iloc[te])
        beta = np.linalg.lstsq(A_tr, y[tr_keep], rcond=None)[0]
        trimmed_oof["OLS"][r, te] = A_te @ beta

        # FGLS-WLS
        wls = fit_fgls_wls(X_core.iloc[tr_keep], y[tr_keep], X_full.iloc[tr_keep])
        trimmed_oof["FGLS-WLS"][r, te] = wls.predict(X_core.iloc[te])

        # GAM / GAMLSS
        gg = fit_gam_gamlss(X_core.iloc[tr_keep], y[tr_keep], spline_df=SPLINE_DF)
        preds = predict_gam_gamlss(gg, X_core.iloc[te])
        trimmed_oof["GAM"][r, te] = preds["GAM"][0]
        trimmed_oof["GAMLSS"][r, te] = preds["GAMLSS"][0]

        # GAMLSS-Score
        A9_tr = add_intercept(X_full.iloc[tr_keep])
        A9_te = add_intercept(X_full.iloc[te])
        beta9 = np.linalg.lstsq(A9_tr, y[tr_keep], rcond=None)[0]
        Xtr_s = X_core.iloc[tr_keep].copy()
        Xte_s = X_core.iloc[te].copy()
        Xtr_s["OLS_score"] = A9_tr @ beta9
        Xte_s["OLS_score"] = A9_te @ beta9
        sc = fit_gam_gamlss(Xtr_s, y[tr_keep], spline_df=SPLINE_DF, scale_features=["OLS_score"])
        trimmed_oof["GAMLSS-Score"][r, te] = predict_gam_gamlss(sc, Xte_s)["GAMLSS"][0]

        # XGBoost
        dtr = xgb.DMatrix(X_core.iloc[tr_keep].to_numpy(float), label=y[tr_keep])
        dte = xgb.DMatrix(X_core.iloc[te].to_numpy(float))
        booster = xgb.train(XGB_PARAMS, dtr, num_boost_round=XGB_NUM_ROUNDS)
        trimmed_oof["XGBoost"][r, te] = booster.predict(dte)

    orig_oof = {
        "OLS": nonlinear_res.oof_mu["OLS"],
        "FGLS-WLS": nonlinear_res.oof_mu["FGLS-WLS"],
        "GAM": nonlinear_res.oof_mu["GAM"],
        "GAMLSS": nonlinear_res.oof_mu["GAMLSS"],
        "GAMLSS-Score": nonlinear_res.oof_mu["GAMLSS-Score"],
        "XGBoost": xgb_res.oof_pred,
    }

    rows = []
    for m in models:
        orig_m = pd.DataFrame([evaluate_predictions(y, orig_oof[m][r]) for r in range(n_repeats)]).mean()
        trim_m = pd.DataFrame([evaluate_predictions(y, trimmed_oof[m][r]) for r in range(n_repeats)]).mean()
        rows.append(
            {
                "Model": m,
                "Original RMSE": float(orig_m["RMSE"]),
                "Trimmed RMSE": float(trim_m["RMSE"]),
                "RMSE Change": float(trim_m["RMSE"] - orig_m["RMSE"]),
                "Original MAE": float(orig_m["MAE"]),
                "Trimmed MAE": float(trim_m["MAE"]),
                "Original R2": float(orig_m["R2"]),
                "Trimmed R2": float(trim_m["R2"]),
            }
        )
    summary_df = pd.DataFrame(rows).set_index("Model")

    # 分位数回归全样本截尾对照
    q_lo, q_hi = np.quantile(y, [0.025, 0.975])
    keep = (y >= q_lo) & (y <= q_hi)
    X_qr_trim = build_design_df(df.loc[keep].reset_index(drop=True), CORE_FEATURES)
    qr_rows = []
    for tau in QR_QUANTILES:
        fit_t = sm.QuantReg(y[keep], X_qr_trim).fit(q=tau, max_iter=10000, p_tol=1e-8, vcov="robust")
        for var in CORE_FEATURES:
            ob = float(qr_res.fits[tau].params[var])
            tb = float(fit_t.params[var])
            qr_rows.append(
                {
                    "quantile": tau,
                    "variable": var,
                    "original_coef": ob,
                    "trimmed_coef": tb,
                    "change": tb - ob,
                    "same_sign": bool(np.sign(ob) == np.sign(tb)),
                }
            )
    return float(np.mean(trim_counts)), summary_df, pd.DataFrame(qr_rows)


def _run_age_quadratic_sensitivity(
    df: pd.DataFrame,
    y: np.ndarray,
    splits: list[CVSplit],
    nonlinear_res: NonlinearStageResult,
    qr_res: QuantileRegressionResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(b) 年龄平方项敏感性检验。"""
    age2_cols = [*CORE_FEATURES, "Age_Centered_Sq"]
    X_age2 = df[age2_cols]
    X_full = df[FULL_TRADITIONAL_FEATURES]
    n_repeats = max(s.repeat for s in splits)
    n = len(y)

    age2_oof = {
        "OLS": np.full((n_repeats, n), np.nan),
        "FGLS-WLS": np.full((n_repeats, n), np.nan),
    }
    for sp in splits:
        r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx
        A_tr = add_intercept(X_age2.iloc[tr])
        A_te = add_intercept(X_age2.iloc[te])
        beta = np.linalg.lstsq(A_tr, y[tr], rcond=None)[0]
        age2_oof["OLS"][r, te] = A_te @ beta

        wls = fit_fgls_wls(X_age2.iloc[tr], y[tr], X_full.iloc[tr])
        age2_oof["FGLS-WLS"][r, te] = wls.predict(X_age2.iloc[te])

    rows = []
    for model_name in ("OLS", "FGLS-WLS"):
        for spec_name, preds in (
            ("五变量基准模型", nonlinear_res.oof_mu[model_name]),
            ("加入年龄平方项", age2_oof[model_name]),
        ):
            for r in range(n_repeats):
                rows.append({"Model": model_name, "Spec": spec_name, **evaluate_predictions(y, preds[r])})
    cv_summary = pd.DataFrame(rows).groupby(["Model", "Spec"])[["RMSE", "MAE", "R2"]].mean()

    X_qr_age2 = build_design_df(df, age2_cols)
    qr_rows = []
    for tau in QR_QUANTILES:
        fit = sm.QuantReg(y, X_qr_age2).fit(q=tau, max_iter=10000, p_tol=1e-8, vcov="robust")
        for var in CORE_FEATURES:
            ob = float(qr_res.fits[tau].params[var])
            nb = float(fit.params[var])
            qr_rows.append(
                {
                    "quantile": tau,
                    "variable": var,
                    "original_coef": ob,
                    "age2_coef": nb,
                    "change": nb - ob,
                    "same_sign": bool(np.sign(ob) == np.sign(nb)),
                }
            )
        qr_rows.append(
            {
                "quantile": tau,
                "variable": "Age_Centered_Sq",
                "original_coef": np.nan,
                "age2_coef": float(fit.params["Age_Centered_Sq"]),
                "change": np.nan,
                "same_sign": np.nan,
            }
        )
    return cv_summary, pd.DataFrame(qr_rows)


def _run_spline_df_sensitivity(
    df: pd.DataFrame,
    y: np.ndarray,
    splits: list[CVSplit],
    nonlinear_res: NonlinearStageResult,
    dfs: tuple[int, ...] = (2, 3, 4, 5),
) -> pd.DataFrame:
    """(c) GAM/GAMLSS 样条自由度敏感性（复用 df=4 基准结果，无全局副作用）。"""
    X_core = df[CORE_FEATURES]
    n_repeats = max(s.repeat for s in splits)
    n = len(y)
    rows = []

    for sdf in dfs:
        if sdf == nonlinear_res.full_model.spline_df:
            oof_pair = {
                m: (nonlinear_res.oof_mu[m], nonlinear_res.oof_sigma[m])
                for m in ("GAM", "GAMLSS")
            }
        else:
            oof_pair = {
                m: (np.full((n_repeats, n), np.nan), np.full((n_repeats, n), np.nan))
                for m in ("GAM", "GAMLSS")
            }
            for sp in splits:
                r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx
                model = fit_gam_gamlss(X_core.iloc[tr], y[tr], spline_df=sdf)
                preds = predict_gam_gamlss(model, X_core.iloc[te])
                for m in ("GAM", "GAMLSS"):
                    oof_pair[m][0][r, te], oof_pair[m][1][r, te] = preds[m]

        for m, (mu_arr, sig_arr) in oof_pair.items():
            for r in range(n_repeats):
                rows.append(
                    {"Spline DF": sdf, "Model": m, **evaluate_distribution(y, mu_arr[r], sig_arr[r])}
                )

    return (
        pd.DataFrame(rows)
        .groupby(["Spline DF", "Model"])[["RMSE", "MAE", "R2", "NLL", "Coverage90", "Width90"]]
        .mean()
    )


def _run_xgb_depth_sensitivity(
    df: pd.DataFrame,
    y: np.ndarray,
    splits: list[CVSplit],
    xgb_res: XGBoostSHAPResult,
    depths: tuple[int, ...] = (1, 2, 3),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(d) XGBoost 树深度敏感性及 SHAP 特征排名 Spearman 一致性。"""
    X_ml = df[CORE_FEATURES].to_numpy(dtype=float)
    n_repeats = max(s.repeat for s in splits)
    n, p = X_ml.shape

    base_depth = int(XGB_PARAMS["max_depth"])
    oof_by_depth: dict[int, np.ndarray] = {}
    shap_by_depth: dict[int, np.ndarray] = {}
    if base_depth in depths:
        oof_by_depth[base_depth] = xgb_res.oof_pred
        shap_by_depth[base_depth] = xgb_res.shap_values

    for depth in depths:
        if depth in oof_by_depth:
            continue
        params = dict(XGB_PARAMS)
        params["max_depth"] = depth
        oof_d = np.full((n_repeats, n), np.nan)
        shap_d = np.full((n_repeats, n, p), np.nan)
        for sp in splits:
            r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx
            dtr = xgb.DMatrix(X_ml[tr], label=y[tr])
            dte = xgb.DMatrix(X_ml[te])
            booster = xgb.train(params, dtr, num_boost_round=XGB_NUM_ROUNDS)
            oof_d[r, te] = booster.predict(dte)
            shap_d[r, te] = booster.predict(dte, pred_contribs=True, approx_contribs=False)[:, :-1]
        oof_by_depth[depth] = oof_d
        shap_by_depth[depth] = shap_d

    perf_rows = []
    for d in depths:
        for r in range(n_repeats):
            perf_rows.append({"Max Depth": d, "Repeat": r + 1, **evaluate_predictions(y, oof_by_depth[d][r])})
    perf_summary = pd.DataFrame(perf_rows).groupby("Max Depth")[["RMSE", "MAE", "R2"]].mean()

    imp_vecs: dict[int, np.ndarray] = {}
    rank_rows = []
    for d in depths:
        imp = np.abs(shap_by_depth[d]).mean(axis=(0, 1))
        imp_vecs[d] = imp
        ranks = pd.Series(imp, index=CORE_FEATURES).rank(ascending=False, method="min")
        for feat in CORE_FEATURES:
            rank_rows.append(
                {
                    "Max Depth": d,
                    "Feature": feat,
                    "Mean Absolute SHAP": float(imp[CORE_FEATURES.index(feat)]),
                    "Rank": float(ranks[feat]),
                }
            )
    rank_pivot = pd.DataFrame(rank_rows).pivot(index="Feature", columns="Max Depth", values="Rank")

    corr_rows = []
    for d1, d2 in ((1, 2), (1, 3), (2, 3)):
        rho = float(stats.spearmanr(imp_vecs[d1], imp_vecs[d2]).statistic)
        corr_rows.append({"Comparison": f"Depth {d1} vs Depth {d2}", "Spearman_rho": rho})
    return perf_summary, rank_pivot, pd.DataFrame(corr_rows)


def run_robustness_suite(
    df: pd.DataFrame,
    nonlinear_res: NonlinearStageResult,
    xgb_res: XGBoostSHAPResult,
    qr_res: QuantileRegressionResult,
) -> RobustnessResult:
    """顺序运行全部四项灵敏度与稳健性检验。"""
    y = df[Y_COL].to_numpy(dtype=float)
    splits = nonlinear_res.splits

    avg_trim, trim_sum, qr_trim = _run_trimming_sensitivity(
        df, y, splits, nonlinear_res, xgb_res, qr_res
    )
    age2_sum, qr_age2 = _run_age_quadratic_sensitivity(df, y, splits, nonlinear_res, qr_res)
    spline_sum = _run_spline_df_sensitivity(df, y, splits, nonlinear_res)
    depth_sum, depth_ranks, rank_corr = _run_xgb_depth_sensitivity(df, y, splits, xgb_res)

    return RobustnessResult(
        avg_trimmed_per_fold=avg_trim,
        sample_trim_summary=trim_sum,
        qr_trim_comparison=qr_trim,
        age2_cv_summary=age2_sum,
        qr_age2_comparison=qr_age2,
        spline_df_summary=spline_sum,
        xgb_depth_summary=depth_sum,
        xgb_depth_ranks=depth_ranks,
        xgb_rank_corr=rank_corr,
    )
