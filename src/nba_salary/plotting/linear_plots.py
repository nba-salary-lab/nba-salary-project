"""Stage 2a / 2b / 3 线性回归与增量检验可视化模块。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import BLUE, CORRELATION_CMAP, GRAY, NAVY, ORANGE, TEAL, configure_matplotlib
from ..incremental import IncrementalTestResult
from ..linear_pipeline import LinearPipelineResult


def _finalize(fig: plt.Figure, save_path: Path | None, show: bool) -> plt.Figure:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _path_title_label(config_name: str) -> str:
    """将配置名转为不含 Stage 前缀的图表路径名称。"""
    if "传统" in config_name:
        return "传统统计量回归路径"
    if "高阶" in config_name:
        return "高阶统计量回归路径"
    return config_name.split("_", 1)[-1]


def plot_residual_diagnostics(
    res: LinearPipelineResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """对比初始 OLS 与 FGLS-WLS 的残差–拟合值散点与残差分布。"""
    configure_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))

    ols_fit = res.full_ols_fit
    wls_fit = res.full_wls_fit
    sqrt_w = np.sqrt(res.weight_model.weights)

    panels = [
        (axes[0], ols_fit.fittedvalues, np.asarray(ols_fit.resid), "初始 OLS 残差", NAVY),
        (axes[1], wls_fit.fittedvalues, sqrt_w * np.asarray(wls_fit.resid), "FGLS-WLS 加权残差", TEAL),
    ]
    for row_axes, fitted, resid, label, color in panels:
        row_axes[0].scatter(fitted, resid, s=16, alpha=0.6, color=color, edgecolors="none")
        row_axes[0].axhline(0, color=GRAY, linestyle="--", linewidth=1)
        row_axes[0].set(xlabel="拟合对数薪资 ln(美元/10000)", ylabel=label, title=f"{label} vs 拟合值")

        row_axes[1].hist(resid, bins=28, color=color, alpha=0.82, edgecolor="white")
        row_axes[1].axvline(0, color=GRAY, linestyle="--", linewidth=1)
        row_axes[1].set(xlabel=label, ylabel="球员人数", title=f"{label}分布")

    fig.suptitle(f"{_path_title_label(res.config.name)}：异方差修正前后残差诊断", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_influence_diagnostics(
    res: LinearPipelineResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制最终 WLS 模型的影响点诊断图（杠杆值 vs 学生化残差 + Top10 Cook's D）。"""
    configure_matplotlib()
    tbl = res.influence_table
    summary = res.influence_summary

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # 左图：杠杆值 vs 外部学生化残差，点大小映射 Cook's D
    sizes = 25 + 1800 * tbl["Cooks_D"].to_numpy()
    colors = np.where(tbl["flag_Cook"], ORANGE, BLUE)
    axes[0].scatter(
        tbl["leverage"],
        tbl["external_studentized"],
        s=sizes,
        c=colors,
        alpha=0.7,
        edgecolors="white",
        linewidths=0.4,
    )
    axes[0].axhline(3.0, color=ORANGE, linestyle="--", linewidth=0.9)
    axes[0].axhline(-3.0, color=ORANGE, linestyle="--", linewidth=0.9)
    axes[0].axvline(summary["leverage_cutoff"], color=GRAY, linestyle="--", linewidth=0.9)
    for _, row in tbl.sort_values("Cooks_D", ascending=False).head(5).iterrows():
        axes[0].annotate(
            row["Player"],
            (row["leverage"], row["external_studentized"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color=NAVY,
        )
    axes[0].set(
        xlabel="加权杠杆值 h",
        ylabel="外部学生化残差",
        title="杠杆值 vs 学生化残差（点面积∝Cook's D）",
    )

    # 右图：Cook's D 前 10 名球员
    top10 = tbl.sort_values("Cooks_D", ascending=False).head(10).iloc[::-1]
    axes[1].barh(top10["Player"], top10["Cooks_D"], color=TEAL, alpha=0.88)
    axes[1].axvline(summary["Cook_cutoff"], color=ORANGE, linestyle="--", linewidth=1, label="4/n 阈值")
    axes[1].set(xlabel="Cook's D", title="Cook's D 最大的 10 名球员")
    axes[1].legend(frameon=False)

    fig.suptitle(f"{_path_title_label(res.config.name)}（最终模型 {res.final_model_id}）：异常值与高影响点诊断", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_cross_correlation_heatmaps(
    res: IncrementalTestResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制传统控制变量与十项高阶指标的 Pearson / Spearman 跨组相关热图。"""
    configure_matplotlib()
    from ..config import ADVANCED_FEATURES, FULL_TRADITIONAL_FEATURES

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for ax, method in zip(axes, ("Pearson", "Spearman")):
        sub = res.correlations[method].loc[FULL_TRADITIONAL_FEATURES, ADVANCED_FEATURES]
        im = ax.imshow(sub.to_numpy(), cmap=CORRELATION_CMAP, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(ADVANCED_FEATURES)))
        ax.set_xticklabels(ADVANCED_FEATURES, rotation=40, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(FULL_TRADITIONAL_FEATURES)))
        ax.set_yticklabels(FULL_TRADITIONAL_FEATURES, fontsize=8.5)
        ax.set_title(f"{method} 跨组相关系数（传统 9 项 × 高阶 10 项）")
        for i in range(sub.shape[0]):
            for j in range(sub.shape[1]):
                val = sub.iloc[i, j]
                txt_color = "white" if abs(val) > 0.55 else NAVY
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="相关系数")
    fig.suptitle("传统统计量与高阶统计量的信息重叠度", fontsize=13)
    return _finalize(fig, save_path, show)


def plot_paired_cv_comparison(
    res: IncrementalTestResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制 A（五变量基准）与 C（加入十项高阶）在 10 轮重复 CV 上的配对误差对比。"""
    configure_matplotlib()
    rep = res.cv_ols_repeat
    a = rep.xs("A", level="model")
    c = rep.xs("C", level="model")
    diff = c - a

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
    metrics = ("RMSE", "MAE", "R2")
    x = np.arange(1, len(a) + 1)

    for col, metric in enumerate(metrics):
        ax_top, ax_bot = axes[0, col], axes[1, col]
        ax_top.plot(x, a[metric], marker="o", color=NAVY, label="A (5传统)")
        ax_top.plot(x, c[metric], marker="s", color=ORANGE, label="C (5传统+10高阶)")
        ax_top.set(title=f"各轮折外 {metric}", xlabel="重复轮次", ylabel=metric)
        ax_top.legend(frameon=False, fontsize=8.5)

        bar_colors = [TEAL if (v < 0 if metric != "R2" else v > 0) else ORANGE for v in diff[metric]]
        ax_bot.bar(x, diff[metric], color=bar_colors, alpha=0.85)
        ax_bot.axhline(0, color=GRAY, linewidth=1)
        ax_bot.axhline(diff[metric].mean(), color=NAVY, linestyle="--", linewidth=1, label=f"均值={diff[metric].mean():+.4f}")
        ax_bot.set(title=f"配对差值 C − A（{metric}）", xlabel="重复轮次", ylabel=f"Δ{metric}")
        ax_bot.legend(frameon=False, fontsize=8.5)

    fig.suptitle("加入十项高阶指标前后的配对折外预测对比（10×5 折 CV）", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)
