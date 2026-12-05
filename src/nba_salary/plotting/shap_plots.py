"""Stage 5.3–5.4 六模型性能对比与 TreeSHAP 可视化模块。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

from ..config import (
    BLUE,
    CORE_FEATURES,
    CORRELATION_CMAP,
    FEATURE_LABELS,
    GRAY,
    MODEL_COLORS,
    NAVY,
    ORANGE,
    TEAL,
    configure_matplotlib,
)
from ..tree_shap import XGBoostSHAPResult


def _finalize(fig: plt.Figure, save_path: Path | None, show: bool) -> plt.Figure:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_six_model_comparison(
    xgb_res: XGBoostSHAPResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制六模型（OLS/WLS/GAM/GAMLSS/GAMLSS-Score/XGBoost）折外 RMSE/MAE/R² 横向对比图。"""
    configure_matplotlib()
    perf = xgb_res.six_model_comparison
    assert perf is not None, "需先传入统计模型 CV 结果以生成六模型对比表。"

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    order = perf.index.tolist()[::-1]
    colors = [MODEL_COLORS[m] for m in order]

    for ax, metric in zip(axes, ("RMSE", "MAE", "R2")):
        vals = perf.loc[order, metric].to_numpy()
        ax.barh(order, vals, color=colors, alpha=0.88)
        span = vals.max() - vals.min()
        pad = max(span * 0.35, 0.005)
        ax.set_xlim(vals.min() - pad, vals.max() + pad * 1.4)
        for idx, v in enumerate(vals):
            ax.text(v + pad * 0.08, idx, f"{v:.4f}", va="center", fontsize=8.5, color=NAVY)
        ax.set(title=f"折外 {metric}", xlabel=metric)

    fig.suptitle("Stage 5.3：六模型 10×5 折样本外预测表现对比", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_shap_global_importance(
    df: pd.DataFrame,
    xgb_res: XGBoostSHAPResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """左图：平均绝对 SHAP 贡献占比；右图：431 名球员的折外 SHAP 分布蜂群（着色为特征高低）。"""
    configure_matplotlib()
    imp = xgb_res.global_importance.iloc[::-1]
    mean_shap = xgb_res.shap_values.mean(axis=0)
    X_core = df[CORE_FEATURES]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # 左图：柱状图
    axes[0].barh(imp["Feature"], imp["Mean Absolute SHAP"], color=TEAL, alpha=0.88)
    for idx, (_, row) in enumerate(imp.iterrows()):
        axes[0].text(
            row["Mean Absolute SHAP"] + 0.012,
            idx,
            f"{row['Mean Absolute SHAP']:.3f} ({row['Contribution Share']*100:.1f}%)",
            va="center",
            fontsize=8.5,
            color=NAVY,
        )
    axes[0].set_xlim(0, imp["Mean Absolute SHAP"].max() * 1.35)
    axes[0].set(xlabel="Mean |SHAP|（对数薪资尺度）", title="全局特征重要性与贡献占比")

    # 右图：特征值着色的 SHAP 分布点图
    rng = np.random.default_rng(42)
    ordered_feats = imp["Feature"].tolist()
    for y_pos, feat in enumerate(ordered_feats):
        fidx = CORE_FEATURES.index(feat)
        vals = X_core[feat].to_numpy(dtype=float)
        norm_vals = (vals - np.quantile(vals, 0.02)) / (
            np.quantile(vals, 0.98) - np.quantile(vals, 0.02) + 1e-12
        )
        norm_vals = np.clip(norm_vals, 0.0, 1.0)
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        sc = axes[1].scatter(
            mean_shap[:, fidx],
            y_pos + jitter,
            c=norm_vals,
            cmap=CORRELATION_CMAP,
            s=14,
            alpha=0.75,
            edgecolors="none",
        )
    axes[1].axvline(0, color=GRAY, linestyle="--", linewidth=1)
    axes[1].set_yticks(range(len(ordered_feats)))
    axes[1].set_yticklabels(ordered_feats)
    axes[1].set(xlabel="跨 10 轮平均折外 SHAP 值", title="个体 SHAP 分布（蓝=低特征值，橙=高特征值）")
    fig.colorbar(sc, ax=axes[1], fraction=0.04, pad=0.02, label="特征分位（低→高）")

    fig.suptitle("Stage 5.4：XGBoost 折外 TreeSHAP 全局特征归因", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_shap_dependence(
    df: pd.DataFrame,
    xgb_res: XGBoostSHAPResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制前三大核心特征（MPG / Age / avg_PTS）的 SHAP 依赖图（叠加 LOWESS 平滑曲线）。"""
    configure_matplotlib()
    mean_shap = xgb_res.shap_values.mean(axis=0)
    top3 = [("MPG", "avg_PTS"), ("Age", "MPG"), ("avg_PTS", "MPG")]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    for ax, (feat, color_feat) in zip(axes, top3):
        fidx = CORE_FEATURES.index(feat)
        x_val = df[feat].to_numpy(dtype=float)
        s_val = mean_shap[:, fidx]
        c_val = df[color_feat].to_numpy(dtype=float)

        sc = ax.scatter(x_val, s_val, c=c_val, cmap=CORRELATION_CMAP, s=20, alpha=0.78, edgecolors="none")
        smooth = lowess(s_val, x_val, frac=0.35, return_sorted=True)
        ax.plot(smooth[:, 0], smooth[:, 1], color=NAVY, linewidth=2.0, label="LOWESS 趋势")
        ax.axhline(0, color=GRAY, linestyle="--", linewidth=0.9)
        ax.set(xlabel=FEATURE_LABELS[feat], ylabel=f"{feat} 的 SHAP 值", title=f"{feat}（着色：{color_feat}）")
        ax.legend(frameon=False, fontsize=8.5)
        fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)

    fig.suptitle("Stage 5.4：核心特征的折外 SHAP 依赖关系", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_shap_interaction_matrix(
    xgb_res: XGBoostSHAPResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """左图：5×5 平均绝对 SHAP 交互矩阵热图；右图：前 6 对特征两两交互排序柱状图。"""
    configure_matplotlib()
    p = len(CORE_FEATURES)
    mat = np.abs(xgb_res.interaction_oof[:, :, :p, :p]).mean(axis=(0, 1))
    # 非对角线乘 2 以表示完整的成对交互贡献强度
    display_mat = mat.copy()
    for i in range(p):
        for j in range(p):
            if i != j:
                display_mat[i, j] = 2.0 * mat[i, j]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    im = axes[0].imshow(display_mat, cmap="YlGnBu")
    axes[0].set_xticks(range(p))
    axes[0].set_xticklabels(CORE_FEATURES, rotation=30, ha="right")
    axes[0].set_yticks(range(p))
    axes[0].set_yticklabels(CORE_FEATURES)
    axes[0].set_title("主效应（对角）与两两交互（非对角）强度矩阵")
    axes[0].grid(False)
    for i in range(p):
        for j in range(p):
            val = display_mat[i, j]
            txt_c = "white" if val > display_mat.max() * 0.55 else NAVY
            axes[0].text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.5, color=txt_c)
    fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.02)

    top_inter = xgb_res.interaction_importance.head(6).iloc[::-1]
    labels = [f"{r['Feature 1']} × {r['Feature 2']}" for _, r in top_inter.iterrows()]
    axes[1].barh(labels, top_inter["Mean Absolute Interaction"], color=ORANGE, alpha=0.88)
    for idx, v in enumerate(top_inter["Mean Absolute Interaction"]):
        axes[1].text(v + 0.002, idx, f"{v:.4f}", va="center", fontsize=8.5, color=NAVY)
    axes[1].set_xlim(0, top_inter["Mean Absolute Interaction"].max() * 1.28)
    axes[1].set(xlabel="Mean |SHAP Interaction|", title="Top 6 特征两两交互强度")

    fig.suptitle("Stage 5.4：XGBoost TreeSHAP 特征交互分析", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)


def plot_shap_waterfalls(
    xgb_res: XGBoostSHAPResult,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """绘制三名代表性球员（最准预测 / 最大正残差 / 最大负残差）的折外 SHAP 个体瀑布归因图。"""
    configure_matplotlib()
    cases = xgb_res.case_players
    detail = xgb_res.case_attribution_detail

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (_, crow) in zip(axes, cases.iterrows()):
        player = crow["Player"]
        sub = detail[detail["Player"] == player].copy()
        sub["abs_val"] = sub["SHAP Contribution"].abs()
        sub = sub.sort_values("abs_val", ascending=True)

        base = float(crow["Base Value"])
        pred = float(crow["Predicted LogSalary"])
        actual = float(crow["Actual LogSalary"])

        running = base
        starts = []
        widths = []
        colors = []
        ylabels = []
        for _, r in sub.iterrows():
            contrib = float(r["SHAP Contribution"])
            starts.append(running)
            widths.append(contrib)
            colors.append(ORANGE if contrib >= 0 else BLUE)
            ylabels.append(f"{r['Feature']}={r['Feature Value']:.2f}")
            running += contrib

        y_pos = np.arange(len(sub))
        ax.barh(y_pos, widths, left=starts, color=colors, alpha=0.88, height=0.58)
        ax.axvline(base, color=GRAY, linestyle="--", linewidth=1, label=f"基准={base:.2f}")
        ax.axvline(pred, color=NAVY, linestyle="-", linewidth=1.3, label=f"预测={pred:.2f}")
        ax.axvline(actual, color=TEAL, linestyle=":", linewidth=1.5, label=f"实际={actual:.2f}")
        for idx, (st, wd) in enumerate(zip(starts, widths)):
            xpos = st + wd + (0.04 if wd >= 0 else -0.04)
            ha = "left" if wd >= 0 else "right"
            ax.text(xpos, idx, f"{wd:+.2f}", va="center", ha=ha, fontsize=8, color=NAVY)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels, fontsize=8.5)
        ax.margins(x=0.18)
        ax.set_xlabel("对数薪资 ln(美元/10000)")
        ax.set_title(f"{player}\n{crow['Case']}", fontsize=10)
        ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    fig.suptitle("Stage 5.4：代表性球员折外预测的个体 TreeSHAP 分解", fontsize=13)
    fig.tight_layout()
    return _finalize(fig, save_path, show)
