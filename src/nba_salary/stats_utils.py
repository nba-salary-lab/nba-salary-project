"""公共统计函数：设计矩阵、OLS/WLS(HC3)、FGLS 方差权重、异方差/VIF/影响点诊断与预测评估。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, het_goldfeldquandt
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor


# ---------------------------------------------------------------------------
# 矩阵与基础指标
# ---------------------------------------------------------------------------
def add_intercept(X: np.ndarray | pd.DataFrame) -> np.ndarray:
    """为二维特征矩阵左侧拼接截距列（常数 1）。"""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return np.column_stack([np.ones(len(arr)), arr])


def build_design_df(df: pd.DataFrame, fields: Sequence[str]) -> pd.DataFrame:
    """按指定字段顺序构建带 const 列的 DataFrame 设计矩阵。"""
    x = df[list(fields)].astype(float).copy()
    x.insert(0, "const", 1.0)
    return x


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """在原始对数薪资尺度上计算 RMSE、MAE、R2。"""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    resid = actual - pred
    sse = float(np.dot(resid, resid))
    sst = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "RMSE": float(np.sqrt(np.mean(resid**2))),
        "MAE": float(np.mean(np.abs(resid))),
        "R2": float(1.0 - sse / sst),
    }


def evaluate_distribution(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    level: float = 0.90,
) -> dict[str, float]:
    """同时评估点预测误差（RMSE/MAE/R2）与正态概率分布指标（NLL/Coverage90/Width90）。"""
    actual = np.asarray(y_true, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    z = float(stats.norm.ppf((1.0 + level) / 2.0))
    lower = mu_arr - z * sigma_arr
    upper = mu_arr + z * sigma_arr
    return {
        **evaluate_predictions(actual, mu_arr),
        "NLL": float(-np.mean(stats.norm.logpdf(actual, loc=mu_arr, scale=sigma_arr))),
        "Coverage90": float(np.mean((actual >= lower) & (actual <= upper))),
        "Width90": float(np.mean(upper - lower)),
    }


# ---------------------------------------------------------------------------
# FGLS 辅助方差权重估计（全项目统一口径）
# ---------------------------------------------------------------------------
@dataclass
class FGLSWeightModel:
    """保存第一阶段辅助方差模型参数，用于训练集加权及验证集条件尺度预测。"""

    beta_ols: np.ndarray
    gamma: np.ndarray
    weight_lower: float
    weight_upper: float
    weight_mean: float
    weights: np.ndarray
    aux_r2: float
    aux_slope_p: float

    def predict_weights(self, X_aux: np.ndarray | pd.DataFrame) -> np.ndarray:
        """基于已训练的方差模型为新样本生成截尾归一化权重。"""
        fitted_ols = add_intercept(X_aux) @ self.beta_ols
        Z = add_intercept(fitted_ols)
        variance = np.exp(np.clip(Z @ self.gamma, -30.0, 30.0))
        raw_w = 1.0 / variance
        return np.clip(raw_w, self.weight_lower, self.weight_upper) / self.weight_mean


def estimate_fgls_weights(
    X_aux: np.ndarray | pd.DataFrame,
    y: np.ndarray,
    eps: float = 1e-8,
    clip_quantiles: tuple[float, float] = (1.0, 99.0),
) -> FGLSWeightModel:
    """两步可行广义最小二乘（FGLS）方差权重估计。

    1. 在完整辅助变量集 X_aux 上拟合 OLS，获取残差 e 与拟合值 y_hat；
    2. 拟合辅助方差回归 log(e^2 + eps) = gamma_0 + gamma_1 * y_hat；
    3. 取预测方差倒数，按 [1%, 99%] 分位截尾并归一化至均值 1。
    """
    X_mat = add_intercept(X_aux)
    y_arr = np.asarray(y, dtype=float)
    if np.linalg.matrix_rank(X_mat) < X_mat.shape[1]:
        raise ValueError("辅助方差模型设计矩阵不满秩。")

    ols_fit = sm.OLS(y_arr, X_mat).fit()
    beta_ols = np.asarray(ols_fit.params, dtype=float)
    y_hat = np.asarray(ols_fit.fittedvalues, dtype=float)
    resid = y_arr - y_hat

    Z = add_intercept(y_hat)
    log_e2 = np.log(resid**2 + eps)
    aux_fit = sm.OLS(log_e2, Z).fit()
    gamma = np.asarray(aux_fit.params, dtype=float)

    log_var = np.clip(Z @ gamma, -30.0, 30.0)
    raw_weights = np.exp(-log_var)
    low, high = np.percentile(raw_weights, clip_quantiles)
    clipped = np.clip(raw_weights, low, high)
    w_mean = float(np.mean(clipped))
    weights = clipped / w_mean

    return FGLSWeightModel(
        beta_ols=beta_ols,
        gamma=gamma,
        weight_lower=float(low),
        weight_upper=float(high),
        weight_mean=w_mean,
        weights=weights,
        aux_r2=float(aux_fit.rsquared),
        aux_slope_p=float(aux_fit.pvalues[1]),
    )


@dataclass
class FGLSWLSModel:
    """已拟合的 FGLS-WLS 回归模型（同时支持点预测与条件尺度预测）。"""

    features: list[str]
    aux_features: list[str]
    beta_wls: np.ndarray
    sigma2_weighted: float
    weight_model: FGLSWeightModel

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return add_intercept(X) @ self.beta_wls

    def predict_distribution(
        self, X: np.ndarray | pd.DataFrame, X_aux: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        mu = self.predict(X)
        w = self.weight_model.predict_weights(X_aux)
        sigma = np.sqrt(self.sigma2_weighted / w)
        return mu, sigma


def fit_fgls_wls(
    X: pd.DataFrame,
    y: np.ndarray,
    X_aux: pd.DataFrame,
) -> FGLSWLSModel:
    """在训练集上估计辅助方差权重并拟合 FGLS-WLS 回归。"""
    y_arr = np.asarray(y, dtype=float)
    weight_model = estimate_fgls_weights(X_aux, y_arr)
    w = weight_model.weights
    sqrt_w = np.sqrt(w)

    X_mat = add_intercept(X)
    if np.linalg.matrix_rank(X_mat) < X_mat.shape[1]:
        raise ValueError("WLS 设计矩阵不满秩。")

    beta_wls = np.linalg.lstsq(X_mat * sqrt_w[:, None], y_arr * sqrt_w, rcond=None)[0]
    resid = y_arr - X_mat @ beta_wls
    sigma2_weighted = float(np.mean(w * resid**2))

    return FGLSWLSModel(
        features=list(X.columns),
        aux_features=list(X_aux.columns),
        beta_wls=beta_wls,
        sigma2_weighted=sigma2_weighted,
        weight_model=weight_model,
    )


# ---------------------------------------------------------------------------
# OLS / WLS 回归拟合、系数表、拟合指标与诊断
# ---------------------------------------------------------------------------
def fit_linear_model(
    df: pd.DataFrame,
    y: np.ndarray,
    fields: Sequence[str],
    weights: np.ndarray | None = None,
    robust: bool = False,
    use_t: bool = True,
):
    """使用 statsmodels 拟合 OLS 或 WLS（可选 HC3 稳健标准误）。"""
    X = build_design_df(df, fields)
    if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
        raise ValueError(f"设计矩阵不满秩：{fields}")
    y_arr = np.asarray(y, dtype=float)
    model = sm.OLS(y_arr, X) if weights is None else sm.WLS(y_arr, X, weights=np.asarray(weights, float))
    if robust:
        return model.fit(cov_type="HC3", use_t=use_t)
    return model.fit()


def extract_coef_table(fit, inference_label: str = "") -> pd.DataFrame:
    """将 statsmodels 拟合结果转为标准系数表 DataFrame。"""
    ci = np.asarray(fit.conf_int())
    df_out = pd.DataFrame(
        {
            "variable": fit.model.exog_names,
            "coef": np.asarray(fit.params, dtype=float),
            "se": np.asarray(fit.bse, dtype=float),
            "stat": np.asarray(fit.tvalues, dtype=float),
            "p": np.asarray(fit.pvalues, dtype=float),
            "ci_low": ci[:, 0],
            "ci_high": ci[:, 1],
        }
    )
    if inference_label:
        df_out["inference"] = inference_label
    return df_out


def compute_fit_metrics(
    fit,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    ic_mode: str = "loglik",
) -> dict[str, float | int]:
    """计算样本内拟合指标（同时给出普通尺度 R2 与加权尺度 R2）。

    Parameters
    ----------
    ic_mode:
        - "loglik": 使用 statsmodels 标准对数似然口径的 AIC/BIC（Stage 2a / 2b 与 Stage 3 统一使用）
        - "rss": 使用省略公共常数项的 n*log(SSE_w/n) + penalty 兼容口径
    """
    y_arr = np.asarray(y, dtype=float)
    w = np.ones_like(y_arr) if weights is None else np.asarray(weights, dtype=float)
    pred = np.asarray(fit.fittedvalues, dtype=float)
    resid = y_arr - pred
    n, p = fit.model.exog.shape

    sse_raw = float(np.dot(resid, resid))
    sst_raw = float(np.sum((y_arr - y_arr.mean()) ** 2))
    r2_raw = 1.0 - sse_raw / sst_raw
    adj_r2_raw = 1.0 - (1.0 - r2_raw) * (n - 1) / (n - p)

    y_w_mean = float(np.average(y_arr, weights=w))
    sse_w = float(np.sum(w * resid**2))
    sst_w = float(np.sum(w * (y_arr - y_w_mean) ** 2))
    r2_w = 1.0 - sse_w / sst_w
    adj_r2_w = 1.0 - (1.0 - r2_w) * (n - 1) / (n - p)

    if ic_mode == "rss":
        aic = float(n * np.log(sse_w / n) + 2.0 * p)
        bic = float(n * np.log(sse_w / n) + np.log(n) * p)
    elif ic_mode == "loglik":
        aic = float(fit.aic)
        bic = float(fit.bic)
    else:
        raise ValueError(f"未知 ic_mode: {ic_mode}")

    return {
        "n": n,
        "k": p - 1,
        "ordinary_R2": r2_raw,
        "ordinary_adj_R2": adj_r2_raw,
        "weighted_R2": r2_w,
        "weighted_adj_R2": adj_r2_w,
        "log_RMSE": float(np.sqrt(np.mean(resid**2))),
        "log_MAE": float(np.mean(np.abs(resid))),
        "AIC": aic,
        "BIC": bic,
        "SSE_w": sse_w,
    }


def compute_vif_table(df: pd.DataFrame, fields: Sequence[str]) -> pd.DataFrame:
    """计算多重共线性 VIF 表（自动排除截距项）。"""
    X = build_design_df(df, fields)
    arr = X.to_numpy(dtype=float)
    rows = [
        {"variable": col, "VIF": float(variance_inflation_factor(arr, idx))}
        for idx, col in enumerate(X.columns)
        if col != "const"
    ]
    return pd.DataFrame(rows, columns=["variable", "VIF"])


def run_heteroskedasticity_diagnostics(
    df: pd.DataFrame,
    y: np.ndarray,
    fields: Sequence[str],
    fit,
    weights: np.ndarray | None = None,
) -> dict[str, float | int]:
    """统一异方差与共线性诊断：Breusch-Pagan、Spearman、Goldfeld-Quandt 与最大 VIF。"""
    X = build_design_df(df, fields).to_numpy(dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = np.ones_like(y_arr) if weights is None else np.asarray(weights, dtype=float)
    sqrt_w = np.sqrt(w)

    weighted_resid = sqrt_w * np.asarray(fit.resid, dtype=float)
    fitted = np.asarray(fit.fittedvalues, dtype=float)

    bp_lm, bp_p, _, bp_f_p = het_breuschpagan(weighted_resid, X, robust=True)
    sp = stats.spearmanr(np.abs(weighted_resid), fitted)

    # 逐变量 Bonferroni 校正 Spearman 秩相关检验
    k_vars = len(fields)
    per_var_p = [
        float(stats.spearmanr(np.abs(weighted_resid), df[col].to_numpy(dtype=float)).pvalue)
        for col in fields
    ]
    sp_bonf_min_p = float(min(min(per_var_p) * k_vars, 1.0)) if per_var_p else np.nan

    order = np.argsort(fitted, kind="stable")
    zy = sqrt_w * y_arr
    zx = sqrt_w[:, None] * X
    n_obs = len(y_arr)
    split_idx = int(0.4 * n_obs)
    drop_n = int(0.2 * n_obs)
    gq_f, _, _ = het_goldfeldquandt(
        zy[order],
        zx[order],
        split=split_idx,
        drop=drop_n,
        alternative="increasing",
    )
    # 显式使用精确自由度 (df_high, df_low)，规避 statsmodels 0.14.6 het_goldfeldquandt 自由度传反问题
    p_cols = zx.shape[1]
    df_low = split_idx - p_cols
    df_high = (n_obs - split_idx - drop_n) - p_cols
    gq_inc_p = float(stats.f.sf(float(gq_f), df_high, df_low))
    gq_dec_p = float(stats.f.cdf(float(gq_f), df_high, df_low))

    vif_df = compute_vif_table(df, fields)
    return {
        "BP_LM": float(bp_lm),
        "BP_df": int(X.shape[1] - 1),
        "BP_p": float(bp_p),
        "BP_F_p": float(bp_f_p),
        "Spearman_rho": float(sp.statistic),
        "Spearman_p": float(sp.pvalue),
        "Spearman_bonf_min_p": sp_bonf_min_p,
        "GQ_increasing_F": float(gq_f),
        "GQ_increasing_p": gq_inc_p,
        "GQ_decreasing_p": gq_dec_p,
        "max_VIF": float(vif_df["VIF"].max()) if len(vif_df) else np.nan,
    }


def compute_influence_diagnostics(
    df: pd.DataFrame,
    y: np.ndarray,
    fields: Sequence[str],
    weights: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """在等价加权 OLS 空间 (sqrt(w)*X, sqrt(w)*y) 计算外部学生化残差、杠杆值与 Cook's D。"""
    y_arr = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    sqrt_w = np.sqrt(w)
    X = build_design_df(df, fields).to_numpy(dtype=float)

    eq_fit = sm.OLS(sqrt_w * y_arr, sqrt_w[:, None] * X).fit()
    infl = OLSInfluence(eq_fit)
    n, p = X.shape

    studentized = np.asarray(infl.resid_studentized_external, dtype=float)
    leverage = np.asarray(infl.hat_matrix_diag, dtype=float)
    cooks_d = np.asarray(infl.cooks_distance[0], dtype=float)

    lev_cut = 2.0 * p / n
    cook_cut = 4.0 / n
    pred = X @ np.asarray(eq_fit.params, dtype=float)

    table = pd.DataFrame(
        {
            "row": np.arange(n),
            "Player": df["Player"].to_numpy(),
            "Team": df["Team"].to_numpy(),
            "Salary_2025_26": df["Salary_2025_26"].to_numpy(dtype=float),
            "actual_logSalary": y_arr,
            "predicted_logSalary": pred,
            "external_studentized": studentized,
            "leverage": leverage,
            "Cooks_D": cooks_d,
            "flag_studentized": np.abs(studentized) > 3.0,
            "flag_leverage": leverage > lev_cut,
            "flag_Cook": cooks_d > cook_cut,
        }
    )
    table["flag_any"] = (
        table["flag_studentized"] | table["flag_leverage"] | table["flag_Cook"]
    )

    summary = {
        "n": n,
        "p": p,
        "studentized_cutoff": 3.0,
        "leverage_cutoff": lev_cut,
        "Cook_cutoff": cook_cut,
        "n_studentized": int(table["flag_studentized"].sum()),
        "n_leverage": int(table["flag_leverage"].sum()),
        "n_Cook": int(table["flag_Cook"].sum()),
        "n_any": int(table["flag_any"].sum()),
    }
    return table, summary


def wald_block_test(fit, block: Sequence[str]) -> tuple[float, int, float]:
    """对 statsmodels 拟合结果中的一组系数做渐近卡方联合 Wald 检验。"""
    cols = list(block)
    effect = fit.params.loc[cols].to_numpy(dtype=float)
    cov = fit.cov_params().loc[cols, cols].to_numpy(dtype=float)
    dof = len(cols)
    if np.linalg.matrix_rank(cov) != dof:
        raise ValueError("Wald 检验协方差子矩阵不满秩。")
    stat = float(effect @ np.linalg.solve(cov, effect))
    p_val = float(stats.chi2.sf(stat, dof))
    return stat, dof, p_val


def run_hc3_reset_test(
    df: pd.DataFrame,
    y: np.ndarray,
    fields: Sequence[str],
    weights: np.ndarray,
    fitted: np.ndarray,
) -> dict[str, float | int]:
    """固定估计权重下的 HC3 Ramsey RESET 检验（二次项与三次项联合 Wald 检验）。"""
    X_base = build_design_df(df, fields).to_numpy(dtype=float)
    y_arr = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    fitted_arr = np.asarray(fitted, dtype=float)
    fitted_z = (fitted_arr - fitted_arr.mean()) / fitted_arr.std()
    X_reset = np.column_stack([X_base, fitted_z**2, fitted_z**3])
    reset_fit = sm.WLS(y_arr, X_reset, weights=w).fit(cov_type="HC3", use_t=False)
    r_mat = np.eye(X_reset.shape[1])[-2:]
    test_res = reset_fit.wald_test(r_mat, use_f=False, scalar=True)
    return {
        "Chi2": float(test_res.statistic),
        "df": 2,
        "p": float(test_res.pvalue),
    }
