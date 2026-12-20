"""Stage 4.1 / 4.2 / 4.5 分位数回归、GAM/GAMLSS 与稳健性检验可视化模块。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy import stats

from ..config import (
    BLUE,
    CORE_FEATURES,
    FEATURE_LABELS,
    GRAY,
    MODEL_COLORS,
    NAVY,
    ORANGE,
    SMOOTH_FEATURES,
    TEAL,
    Y_COL,
    configure_matplotlib,
)
from ..nonlinear import NonlinearStageResult
from ..quantile import QuantileRegressionResult
from ..robustness import RobustnessResult


def _finalize(fig: plt.Figure, save_path: Path | None, show: bool) -> plt.Figure:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_quantile_profiles(
    qr_res: QuantileRegressionResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制五变量在不同条件分位点上的系数剖面与 95% 置信带（叠加 FGLS-WLS 均值虚线）。"""
    configure_matplotlib()
    tbl = qr_res.coef_table
    wls_mean = qr_res.mean_vs_median["FGLS_WLS_mean"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8))
    flat_axes = axes.ravel()

    for idx, var in enumerate(CORE_FEATURES):
        ax = flat_axes[idx]
        sub = tbl[tbl["variable"] == var].sort_values("quantile")
        q = sub["quantile"].to_numpy()
        ax.plot(q, sub["coef"], marker="o", color=NAVY, linewidth=2, label="QR 估计")
        ax.fill_between(q, sub["ci_low"], sub["ci_high"], color=BLUE, alpha=0.2, label="95% 稳健 CI")
        ax.axhline(wls_mean[var], color=ORANGE, linestyle="--", linewidth=1.4, label="FGLS-WLS 均值")
        ax.axhline(0, color=GRAY, linestyle=":", linewidth=0.9)
        ax.set(title=var, xlabel="条件分位点 τ", ylabel="回归系数")
        ax.set_xticks(q)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.5)

    flat_axes[-1].axis("off")
    fig.suptitle("五变量条件分位数回归系数剖面（τ = 0.10 至 0.90）", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_gamlss_smooth_effects(
    df: pd.DataFrame,
    nl_res: NonlinearStageResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制 GAM 与 GAMLSS 在中位数参照点上的部分非线性平滑函数及 95% 逐点置信带。"""
    configure_matplotlib()
    model = nl_res.full_model
    X_core = df[CORE_FEATURES]
    ref = X_core.median().to_frame().T
    B_ref = np.asarray(
        build_design_matrices([model.design_info], ref.rename(columns={"eFG%": "eFG"}))[0],
        dtype=float,
    )
    z_crit = float(stats.norm.ppf(0.975))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, feat in zip(axes, SMOOTH_FEATURES):
        grid = np.linspace(X_core[feat].quantile(0.02), X_core[feat].quantile(0.98), 200)
        new_X = pd.concat([ref] * len(grid), ignore_index=True)
        new_X[feat] = grid
        B_new = np.asarray(
            build_design_matrices([model.design_info], new_X.rename(columns={"eFG%": "eFG"}))[0],
            dtype=float,
        )
        D = B_new - B_ref
        eff_gamlss = D @ model.beta_gamlss
        eff_gam = D @ model.beta_gam
        se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, nl_res.inference.cov_beta, D), 0.0))

        ax.plot(grid, eff_gamlss, linewidth=2, color=MODEL_COLORS["GAMLSS"], label="GAMLSS")
        ax.plot(grid, eff_gam, linestyle="--", linewidth=1.8, color=MODEL_COLORS["GAM"], label="GAM")
        ax.fill_between(
            grid,
            eff_gamlss - z_crit * se,
            eff_gamlss + z_crit * se,
            alpha=0.18,
            color=MODEL_COLORS["GAMLSS"],
            label="GAMLSS 95% CI",
        )
        ax.axhline(0, linestyle="--", color=GRAY, linewidth=0.9)
        ax.plot(X_core[feat], np.full(len(X_core), 0.025), "|", transform=ax.get_xaxis_transform(), alpha=0.14, color=NAVY)
        ax.set(xlabel=FEATURE_LABELS[feat], ylabel="对数薪资部分变化", title=feat)
        ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle("GAM 与 GAMLSS 非线性部分均值函数（df=4 自然三次样条）", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_gamlss_scale_ratio(
    df: pd.DataFrame,
    nl_res: NonlinearStageResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制相对于平均场均上场时间（MPG）的条件尺度比曲线及 95% 稳健置信带。"""
    configure_matplotlib()
    scale_inf = nl_res.inference.scale_inference
    mpg_row = scale_inf.loc[scale_inf["Variable"] == "MPG"].iloc[0]
    mpg = df["MPG"].to_numpy(dtype=float)
    mpg_mean = float(mpg.mean())
    mpg_sd = float(mpg.std(ddof=0))

    grid = np.linspace(np.quantile(mpg, 0.02), np.quantile(mpg, 0.98), 200)
    z_grid = (grid - mpg_mean) / mpg_sd
    gamma = float(mpg_row["Gamma"])
    se = float(mpg_row["Robust SE"])
    z_crit = float(stats.norm.ppf(0.975))

    ratio = np.exp(gamma * z_grid)
    ci_lo = np.exp((gamma - z_crit * se) * z_grid)
    ci_hi = np.exp((gamma + z_crit * se) * z_grid)
    lo, hi = np.minimum(ci_lo, ci_hi), np.maximum(ci_lo, ci_hi)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(grid, ratio, color=MODEL_COLORS["GAMLSS"], linewidth=2.2, label="条件尺度比")
    ax.fill_between(grid, lo, hi, color=MODEL_COLORS["GAMLSS"], alpha=0.18, label="95% 稳健置信带")
    ax.axhline(1.0, color=GRAY, linestyle="--", linewidth=1, label="参考线（比值=1）")
    ax.axvline(mpg_mean, color=ORANGE, linestyle=":", linewidth=1.1, label=f"平均 MPG={mpg_mean:.1f}")
    drop_pct = (1.0 - float(mpg_row["Scale Ratio"])) * 100.0
    ax.set(
        xlabel="场均上场时间 MPG（分钟/场）",
        ylabel="相对平均 MPG 的条件尺度比",
        title=f"GAMLSS 条件尺度随上场时间的变化（每+1 SD 降低 {drop_pct:.1f}%）",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_gamlss_diagnostics(
    df: pd.DataFrame,
    nl_res: NonlinearStageResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制 GAMLSS 条件分布四联诊断图：标准化残差图、正态 Q-Q、折外 PIT 直方图与区间校准曲线。"""
    configure_matplotlib()
    y = df[Y_COL].to_numpy(dtype=float)
    std_res = nl_res.inference.std_residuals
    mu_full = nl_res.inference.mu_full

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))

    # 1. 标准化残差 vs 拟合值
    axes[0, 0].scatter(mu_full, std_res, s=16, alpha=0.6, color=BLUE, edgecolors="none")
    axes[0, 0].axhline(0, color=GRAY, linestyle="--", linewidth=1)
    axes[0, 0].axhline(1.96, color=ORANGE, linestyle=":", linewidth=0.9)
    axes[0, 0].axhline(-1.96, color=ORANGE, linestyle=":", linewidth=0.9)
    axes[0, 0].set(xlabel="GAMLSS 拟合均值", ylabel="标准化残差", title="全样本标准化残差")

    # 2. 正态 Q-Q 图
    osm, osr = stats.probplot(std_res, dist="norm")[0]
    axes[0, 1].scatter(osm, osr, s=16, alpha=0.65, color=NAVY, edgecolors="none")
    lim = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
    axes[0, 1].plot(lim, lim, color=ORANGE, linestyle="--", linewidth=1.2)
    axes[0, 1].set(xlabel="理论正态分位数", ylabel="标准化残差分位数", title="标准化残差正态 Q-Q 图")

    # 3. 第一轮折外 PIT 直方图
    pit = stats.norm.cdf(y, loc=nl_res.oof_mu["GAMLSS"][0], scale=nl_res.oof_sigma["GAMLSS"][0])
    axes[1, 0].hist(pit, bins=10, range=(0, 1), density=True, color=TEAL, alpha=0.82, edgecolor="white")
    axes[1, 0].axhline(1.0, color=ORANGE, linestyle="--", linewidth=1.2, label="理想均匀分布")
    axes[1, 0].set(xlabel="折外概率积分变换（PIT）", ylabel="密度", title="第 1 轮折外 PIT 直方图")
    axes[1, 0].legend(frameon=False)

    # 4. 10 轮折外预测区间校准曲线
    levels = np.linspace(0.10, 0.95, 18)
    for m_name in ("FGLS-WLS", "GAM", "GAMLSS"):
        covs = []
        for lv in levels:
            z = stats.norm.ppf((1.0 + lv) / 2.0)
            lo = nl_res.oof_mu[m_name] - z * nl_res.oof_sigma[m_name]
            hi = nl_res.oof_mu[m_name] + z * nl_res.oof_sigma[m_name]
            covs.append(float(np.mean((y[None, :] >= lo) & (y[None, :] <= hi))))
        axes[1, 1].plot(levels, covs, marker="o", markersize=3.5, color=MODEL_COLORS[m_name], label=m_name)
    axes[1, 1].plot([0.1, 0.95], [0.1, 0.95], color=GRAY, linestyle="--", linewidth=1, label="理想校准")
    axes[1, 1].set(xlabel="名义覆盖率", ylabel="实际折外覆盖率", title="10 轮折外预测区间校准曲线")
    axes[1, 1].legend(frameon=False, fontsize=8.5)

    fig.suptitle("GAMLSS 条件分布与概率预测诊断", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_robustness_summary(
    rob_res: RobustnessResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制 Stage 4.5 四项灵敏度与稳健性检验 2×2 汇总图。"""
    configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))

    # (a) 截尾敏感性（RMSE 变化）
    trim_df = rob_res.sample_trim_summary
    ax = axes[0, 0]
    colors = [MODEL_COLORS[m] for m in trim_df.index]
    ax.barh(trim_df.index, trim_df["RMSE Change"], color=colors, alpha=0.88)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set(xlabel="截尾后折外 RMSE 变化（+表示误差上升）", title="(a) 训练折 2.5%/97.5% 截尾敏感性")

    # (b) 年龄平方项
    age_df = rob_res.age2_cv_summary["RMSE"].unstack("Spec")
    ax = axes[0, 1]
    x = np.arange(len(age_df))
    w = 0.34
    ax.bar(x - w / 2, age_df["五变量基准模型"], width=w, color=NAVY, label="五变量基准")
    ax.bar(x + w / 2, age_df["加入年龄平方项"], width=w, color=ORANGE, label="加入 Age_Centered_Sq")
    ax.set_xticks(x)
    ax.set_xticklabels(age_df.index)
    ymin = float(age_df.to_numpy().min()) - 0.015
    ymax = float(age_df.to_numpy().max()) + 0.010
    ax.set_ylim(ymin, ymax)
    ax.set(ylabel="折外 RMSE", title="(b) 年龄平方项对线性模型折外 RMSE 的影响")
    ax.legend(frameon=False)

    # (c) 样条自由度 df=2..5
    df_sum = rob_res.spline_df_summary
    ax = axes[1, 0]
    dfs = sorted(df_sum.index.get_level_values("Spline DF").unique())
    for m in ("GAM", "GAMLSS"):
        sub = df_sum.xs(m, level="Model")
        ax.plot(dfs, sub.loc[dfs, "RMSE"], marker="o", linewidth=2, color=MODEL_COLORS[m], label=f"{m} RMSE")
    ax.set_xticks(dfs)
    ax.set(xlabel="样条自由度 df", ylabel="折外 RMSE", title="(c) GAM/GAMLSS 样条自由度敏感性")
    ax.legend(frameon=False)

    # (d) XGBoost 树深 1..3
    depth_df = rob_res.xgb_depth_summary
    ax = axes[1, 1]
    depths = depth_df.index.to_numpy()
    ax.plot(depths, depth_df["RMSE"], marker="s", linewidth=2.2, color=MODEL_COLORS["XGBoost"])
    for d, val in zip(depths, depth_df["RMSE"]):
        ax.annotate(f"{val:.4f}", (d, val), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(depths)
    ax.margins(x=0.12, y=0.22)
    min_rho = float(rob_res.xgb_rank_corr["Spearman_rho"].min())
    ax.set(
        xlabel="最大树深 max_depth",
        ylabel="折外 RMSE",
        title=f"(d) XGBoost 树深度敏感性（SHAP 排序最小 ρ={min_rho:.2f}）",
    )

    fig.suptitle("四项灵敏度分析与稳健性检验汇总", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)
