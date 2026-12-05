"""Stage 5.1–5.2：GAM（自然三次样条）与 GAMLSS（正态位置–尺度模型）。

提供：
  - fit_gam_gamlss / predict_gam_gamlss（无全局状态依赖，显式接受 spline_df 与 scale_features）
  - 联合似然 Hessian 与 Sandwich 稳健协方差推断
  - 尺度子模型参数检验 & 样条非线性成分联合 Wald 检验
  - 五种统计模型（OLS / FGLS-WLS / GAM / GAMLSS / GAMLSS-Score）的统一折外点/分布评估
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from scipy import stats
from scipy.optimize import minimize
from statsmodels.stats.multitest import multipletests

from .config import (
    CORE_FEATURES,
    FULL_TRADITIONAL_FEATURES,
    N_REPEATS,
    N_SPLITS,
    RANDOM_SEED,
    SCALE_FEATURES,
    SMOOTH_FEATURES,
    SPLINE_DF,
    Y_COL,
)
from .cv import CVSplit, make_cv_splits, summarize_oof_distribution
from .stats_utils import add_intercept, fit_fgls_wls


def make_gam_formula(spline_df: int = SPLINE_DF) -> str:
    """构造 GAM/GAMLSS 均值方程的 patsy 自然三次样条公式。"""
    return (
        f"1 + cr(Age, df={spline_df}, constraints='center')"
        f" + cr(avg_PTS, df={spline_df}, constraints='center')"
        f" + cr(MPG, df={spline_df}, constraints='center')"
        " + eFG + avg_TRB"
    )


@dataclass
class GAMGAMLSSModel:
    """同时保存同一均值结构下的 GAM 与 GAMLSS 拟合参数。"""

    spline_df: int
    scale_features: list[str]
    design_info: object
    center: np.ndarray
    scale: np.ndarray
    beta_gam: np.ndarray
    sigma_gam: float
    beta_gamlss: np.ndarray
    gamma: np.ndarray
    opt_success: bool
    opt_nit: int
    opt_max_grad: float


def fit_gam_gamlss(
    X: pd.DataFrame,
    y: np.ndarray,
    spline_df: int = SPLINE_DF,
    scale_features: Sequence[str] | None = None,
) -> GAMGAMLSSModel:
    """在训练集上同步拟合 GAM（等方差样条）与 GAMLSS（剖面似然位置–尺度模型）。"""
    scale_cols = list(SCALE_FEATURES if scale_features is None else scale_features)
    y_arr = np.asarray(y, dtype=float)
    formula = make_gam_formula(spline_df)

    B_df = dmatrix(formula, X.rename(columns={"eFG%": "eFG"}), return_type="dataframe")
    B = np.asarray(B_df, dtype=float)
    if np.linalg.matrix_rank(B) < B.shape[1]:
        raise ValueError("GAM/GAMLSS 均值设计矩阵不满秩。")

    S = X[scale_cols].to_numpy(dtype=float)
    center = S.mean(axis=0)
    scale = S.std(axis=0)
    Z = add_intercept((S - center) / scale)

    # 1. GAM 均值模型
    beta_gam = np.linalg.lstsq(B, y_arr, rcond=None)[0]
    sigma_gam = float(np.sqrt(np.mean((y_arr - B @ beta_gam) ** 2)))

    # 2. GAMLSS 剖面负对数似然（给定 gamma 解析求 WLS beta）
    def profile_nll(gamma: np.ndarray) -> tuple[float, np.ndarray]:
        log_sigma = Z @ gamma
        inv_sigma = np.exp(-log_sigma)
        beta = np.linalg.lstsq(B * inv_sigma[:, None], y_arr * inv_sigma, rcond=None)[0]
        resid = y_arr - B @ beta
        r2 = (resid * inv_sigma) ** 2
        loss = float(np.mean(0.5 * np.log(2.0 * np.pi) + log_sigma + 0.5 * r2))
        grad = Z.T @ (1.0 - r2) / len(y_arr)
        return loss, grad

    gamma_init = np.zeros(Z.shape[1], dtype=float)
    gamma_init[0] = np.log(sigma_gam)
    bounds = [(-5.0, 3.0)] + [(-2.0, 2.0)] * (Z.shape[1] - 1)
    opt = minimize(
        profile_nll,
        gamma_init,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not opt.success:
        raise RuntimeError(f"GAMLSS 优化失败：{opt.message}")

    gamma = np.asarray(opt.x, dtype=float)
    sigma_gamlss = np.exp(Z @ gamma)
    beta_gamlss = np.linalg.lstsq(B / sigma_gamlss[:, None], y_arr / sigma_gamlss, rcond=None)[0]

    return GAMGAMLSSModel(
        spline_df=spline_df,
        scale_features=scale_cols,
        design_info=B_df.design_info,
        center=center,
        scale=scale,
        beta_gam=beta_gam,
        sigma_gam=sigma_gam,
        beta_gamlss=beta_gamlss,
        gamma=gamma,
        opt_success=bool(opt.success),
        opt_nit=int(opt.nit),
        opt_max_grad=float(np.max(np.abs(opt.jac))),
    )


def predict_gam_gamlss(
    model: GAMGAMLSSModel, X: pd.DataFrame
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """对新样本输出 GAM 与 GAMLSS 的 (条件均值 mu, 条件标准差 sigma)。"""
    B = np.asarray(
        build_design_matrices([model.design_info], X.rename(columns={"eFG%": "eFG"}))[0],
        dtype=float,
    )
    S = X[model.scale_features].to_numpy(dtype=float)
    Z = add_intercept((S - model.center) / model.scale)
    return {
        "GAM": (B @ model.beta_gam, np.full(len(X), model.sigma_gam, dtype=float)),
        "GAMLSS": (B @ model.beta_gamlss, np.exp(Z @ model.gamma)),
    }


@dataclass
class GAMLSSInferenceResult:
    """全样本 GAMLSS 的稳健统计推断与非线性检验结果。"""

    cov_beta: np.ndarray
    cov_gamma: np.ndarray
    scale_inference: pd.DataFrame
    scale_wald_chi2: float
    scale_wald_p: float
    nonlinear_tests: pd.DataFrame
    residual_stats: pd.Series
    std_residuals: np.ndarray
    mu_full: np.ndarray
    sigma_full: np.ndarray


def run_gamlss_inference(
    model: GAMGAMLSSModel, X_core: pd.DataFrame, y: np.ndarray
) -> GAMLSSInferenceResult:
    """计算 GAMLSS 联合似然 Sandwich 协方差、尺度推断、非线性 Wald 检验与残差诊断。"""
    y_arr = np.asarray(y, dtype=float)
    B = np.asarray(
        build_design_matrices([model.design_info], X_core.rename(columns={"eFG%": "eFG"}))[0],
        dtype=float,
    )
    Z = add_intercept((X_core[model.scale_features].to_numpy(float) - model.center) / model.scale)
    mu, sigma = predict_gam_gamlss(model, X_core)["GAMLSS"]
    e = y_arr - mu
    w = 1.0 / (sigma**2)
    p, q = B.shape[1], Z.shape[1]

    # 联合似然 Hessian 与得分矩阵
    H_bb = B.T @ (w[:, None] * B)
    H_bg = 2.0 * B.T @ ((e * w)[:, None] * Z)
    H_gg = 2.0 * Z.T @ ((e**2 * w)[:, None] * Z)
    H = np.block([[H_bb, H_bg], [H_bg.T, H_gg]])
    if np.linalg.eigvalsh(H).min() <= 0:
        raise ValueError("GAMLSS Hessian 矩阵非正定。")

    scores = np.column_stack([-B * (e * w)[:, None], Z * (1.0 - e**2 * w)[:, None]])
    H_inv = np.linalg.solve(H, np.eye(p + q))
    cov_joint = H_inv @ (scores.T @ scores) @ H_inv
    cov_joint = 0.5 * (cov_joint + cov_joint.T)
    cov_beta = cov_joint[:p, :p]
    cov_gamma = cov_joint[p:, p:]
    theta = np.r_[model.beta_gamlss, model.gamma]

    def wald_test(R: np.ndarray) -> tuple[float, float]:
        diff = R @ theta
        V = R @ cov_joint @ R.T
        stat = float(diff @ np.linalg.solve(V, diff))
        return stat, float(stats.chi2.sf(stat, R.shape[0]))

    # 1. 尺度参数稳健推断
    z_crit = float(stats.norm.ppf(0.975))
    se_gamma = np.sqrt(np.diag(cov_gamma))
    z_gamma = model.gamma / se_gamma
    scale_inf = pd.DataFrame(
        {
            "Variable": ["Intercept"] + model.scale_features,
            "Gamma": model.gamma,
            "Robust SE": se_gamma,
            "P-value": 2.0 * stats.norm.sf(np.abs(z_gamma)),
            "Scale Ratio": np.exp(model.gamma),
            "Ratio CI Lower": np.exp(model.gamma - z_crit * se_gamma),
            "Ratio CI Upper": np.exp(model.gamma + z_crit * se_gamma),
        }
    )
    R_scale = np.eye(p + q)[p + 1 :]
    scale_wald, scale_p = wald_test(R_scale)

    # 2. 平滑项非线性成分联合 Wald 检验（剔除常数与线性子空间后的正交补）
    nl_rows = []
    for feat in SMOOTH_FEATURES:
        term = next(
            t for t in model.design_info.term_name_slices if t.startswith(f"cr({feat},")
        )
        sl = model.design_info.term_name_slices[term]
        B_term = B[:, sl]
        A = add_intercept(X_core[[feat]])
        B_nl = B_term - A @ np.linalg.lstsq(A, B_term, rcond=None)[0]
        _, svals, Vt = np.linalg.svd(B_nl, full_matrices=False)
        rank = int(np.sum(svals > svals[0] * 1e-8))
        if rank == 0:
            continue
        R = np.zeros((rank, p + q))
        R[:, sl] = Vt[:rank]
        stat, p_val = wald_test(R)
        nl_rows.append({"Variable": feat, "Wald Chi2": stat, "df": rank, "P-value": p_val})
    nl_df = pd.DataFrame(nl_rows)
    nl_df["Holm P-value"] = multipletests(nl_df["P-value"].to_numpy(), method="holm")[1]

    # 3. 标准化残差分布摘要
    std_resid = e / sigma
    resid_stats = pd.Series(
        {
            "Mean": float(np.mean(std_resid)),
            "Std": float(np.std(std_resid, ddof=0)),
            "Skewness": float(stats.skew(std_resid)),
            "Excess Kurtosis": float(stats.kurtosis(std_resid)),
            "Within ±1.96": float(np.mean(np.abs(std_resid) <= 1.96)),
        },
        name="GAMLSS",
    )

    return GAMLSSInferenceResult(
        cov_beta=cov_beta,
        cov_gamma=cov_gamma,
        scale_inference=scale_inf,
        scale_wald_chi2=scale_wald,
        scale_wald_p=scale_p,
        nonlinear_tests=nl_df,
        residual_stats=resid_stats,
        std_residuals=std_resid,
        mu_full=mu,
        sigma_full=sigma,
    )


@dataclass
class NonlinearStageResult:
    """Stage 5.1–5.2 全套结果（全样本模型 + 推断 + 五模型统一折外验证）。"""

    full_model: GAMGAMLSSModel
    inference: GAMLSSInferenceResult
    splits: list[CVSplit]
    oof_mu: dict[str, np.ndarray]
    oof_sigma: dict[str, np.ndarray]
    cv_per_repeat: pd.DataFrame
    cv_mean: pd.DataFrame
    cv_std: pd.DataFrame


def run_nonlinear_stage(
    df: pd.DataFrame,
    spline_df: int = SPLINE_DF,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    seed: int = RANDOM_SEED,
) -> NonlinearStageResult:
    """运行 Stage 5.1–5.2：全样本 GAM/GAMLSS 推断 + 五统计模型统一折外分布验证。"""
    X_core = df[CORE_FEATURES].copy()
    X_full = df[FULL_TRADITIONAL_FEATURES].copy()
    y = df[Y_COL].to_numpy(dtype=float)
    n = len(df)

    full_model = fit_gam_gamlss(X_core, y, spline_df=spline_df)
    inference = run_gamlss_inference(full_model, X_core, y)

    splits = make_cv_splits(
        n, n_splits=n_splits, n_repeats=n_repeats, base_seed=seed, seed_offset=1
    )
    model_names = ["OLS", "FGLS-WLS", "GAM", "GAMLSS", "GAMLSS-Score"]
    oof_mu = {m: np.full((n_repeats, n), np.nan) for m in model_names}
    oof_sigma = {m: np.full((n_repeats, n), np.nan) for m in model_names}

    for sp in splits:
        r, tr, te = sp.repeat - 1, sp.train_idx, sp.test_idx

        # 1. 五变量 OLS
        A_tr = add_intercept(X_core.iloc[tr])
        A_te = add_intercept(X_core.iloc[te])
        beta_ols = np.linalg.lstsq(A_tr, y[tr], rcond=None)[0]
        oof_mu["OLS"][r, te] = A_te @ beta_ols
        oof_sigma["OLS"][r, te] = float(np.sqrt(np.mean((y[tr] - A_tr @ beta_ols) ** 2)))

        # 2. 五变量 FGLS-WLS（九变量辅助方差）
        wls_model = fit_fgls_wls(X_core.iloc[tr], y[tr], X_full.iloc[tr])
        mu_wls, sig_wls = wls_model.predict_distribution(X_core.iloc[te], X_full.iloc[te])
        oof_mu["FGLS-WLS"][r, te] = mu_wls
        oof_sigma["FGLS-WLS"][r, te] = sig_wls

        # 3 & 4. GAM & GAMLSS
        gg_model = fit_gam_gamlss(X_core.iloc[tr], y[tr], spline_df=spline_df)
        preds = predict_gam_gamlss(gg_model, X_core.iloc[te])
        for m in ("GAM", "GAMLSS"):
            oof_mu[m][r, te], oof_sigma[m][r, te] = preds[m]

        # 5. GAMLSS-Score（用折内九变量 OLS 拟合分数驱动尺度方程）
        A9_tr = add_intercept(X_full.iloc[tr])
        A9_te = add_intercept(X_full.iloc[te])
        beta9 = np.linalg.lstsq(A9_tr, y[tr], rcond=None)[0]
        X_tr_sc = X_core.iloc[tr].copy()
        X_te_sc = X_core.iloc[te].copy()
        X_tr_sc["OLS_score"] = A9_tr @ beta9
        X_te_sc["OLS_score"] = A9_te @ beta9
        sc_model = fit_gam_gamlss(
            X_tr_sc, y[tr], spline_df=spline_df, scale_features=["OLS_score"]
        )
        mu_sc, sig_sc = predict_gam_gamlss(sc_model, X_te_sc)["GAMLSS"]
        oof_mu["GAMLSS-Score"][r, te] = mu_sc
        oof_sigma["GAMLSS-Score"][r, te] = sig_sc

    cv_per_repeat, cv_mean, cv_std = summarize_oof_distribution(y, oof_mu, oof_sigma)

    return NonlinearStageResult(
        full_model=full_model,
        inference=inference,
        splits=splits,
        oof_mu=oof_mu,
        oof_sigma=oof_sigma,
        cv_per_repeat=cv_per_repeat,
        cv_mean=cv_mean,
        cv_std=cv_std,
    )
