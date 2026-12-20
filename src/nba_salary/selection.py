"""固定权重下的七种变量筛选引擎（同时服务于 Stage 2a 与 Stage 2b）。

涵盖：
1. 全子集回归（加权调整 R2、AIC、BIC，外加 Mallows' Cp 参考）
2. 偏 F 检验逐步筛选（前进法、后退法、双向逐步）
3. 加权 Lasso（支持 2a 的 LassoCV 口径与 2b 的折内加权标准化路径口径）
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold

from .stats_utils import compute_fit_metrics, fit_linear_model


def check_age_hierarchy(fields: Sequence[str]) -> bool:
    """年龄多项式层级约束：若包含 Age_Centered_Sq，则必须同时包含 Age。"""
    return "Age_Centered_Sq" not in fields or "Age" in fields


def _ordered(fields: Sequence[str], candidate_order: Sequence[str]) -> list[str]:
    selected = set(fields)
    return [f for f in candidate_order if f in selected]


@dataclass
class SelectionResult:
    """七种筛选方法的完整汇总结果。"""

    all_subsets: pd.DataFrame
    selected_by_method: dict[str, tuple[str, ...]]
    method_comparison: pd.DataFrame
    variable_frequency: pd.DataFrame
    stepwise_trace: pd.DataFrame
    lasso_info: dict[str, object]
    unique_candidates: dict[str, list[str]]


def _run_weighted_lasso_cv(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    candidate_vars: Sequence[str],
    seed: int,
) -> tuple[list[str], dict[str, object]]:
    """Stage 2a 口径：全样本加权标准化 + sqrt(w) 变换后用 LassoCV 选 alpha。"""
    w = weights / np.mean(weights)
    sqrt_w = np.sqrt(w)
    x_mean = np.average(X, axis=0, weights=w)
    y_mean = np.average(y, weights=w)
    x_std = np.sqrt(np.average((X - x_mean) ** 2, axis=0, weights=w))
    if np.any(x_std < 1e-12):
        raise ValueError("存在近零方差自变量，无法执行 Lasso 标准化。")

    X_lasso = ((X - x_mean) / x_std) * sqrt_w[:, None]
    y_lasso = (y - y_mean) * sqrt_w
    alpha_max = float(np.max(np.abs(X_lasso.T @ y_lasso)) / len(y))
    alpha_grid = np.geomspace(alpha_max, alpha_max / 1000.0, 120)

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    lasso_cv = LassoCV(
        alphas=alpha_grid,
        cv=cv,
        fit_intercept=False,
        max_iter=100000,
        tol=1e-6,
        random_state=seed,
    ).fit(X_lasso, y_lasso)

    selected = [var for var, coef in zip(candidate_vars, lasso_cv.coef_) if abs(coef) > 1e-6]
    coef_df = pd.DataFrame(
        {
            "variable": list(candidate_vars),
            "std_lasso_coef": lasso_cv.coef_,
            "kept": [var in selected for var in candidate_vars],
        }
    )
    return selected, {
        "alpha": float(lasso_cv.alpha_),
        "selected": selected,
        "coef_table": coef_df,
    }


def _weighted_standardize(
    x: np.ndarray, target: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    mu = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    if np.any(scale <= 0):
        raise ValueError("Lasso 训练折中存在零方差变量。")
    ym = float(np.average(target, weights=w))
    return (x - mu) / scale, target - ym, mu, scale, ym


def _lasso_path_fit(
    x: np.ndarray, target: np.ndarray, w: np.ndarray, ratios: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    wn = w / np.mean(w)
    z, yc, mu, scale, ym = _weighted_standardize(x, target, wn)
    root = np.sqrt(wn)
    alpha_max = float(np.max(np.abs(z.T @ (wn * yc))) / len(yc))
    model = Lasso(fit_intercept=False, max_iter=50000, tol=1e-9, warm_start=True)
    path = []
    for ratio in ratios:
        model.set_params(alpha=alpha_max * float(ratio))
        model.fit(root[:, None] * z, root * yc)
        path.append(model.coef_.copy())
    return np.asarray(path), mu, scale, ym, alpha_max


def _run_weighted_lasso_inner(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    candidate_vars: Sequence[str],
    seed: int,
    enforce_hierarchy: bool,
) -> tuple[list[str], dict[str, object]]:
    """Stage 2b 口径：每折独立加权标准化，在相对惩罚比例网格上最小化加权验证 MSE。"""
    ratios = np.logspace(0, -4, 100)
    inner = KFold(n_splits=5, shuffle=True, random_state=seed)
    losses = []
    for tr, va in inner.split(X):
        path, mu, scale, ym, _ = _lasso_path_fit(X[tr], y[tr], weights[tr], ratios)
        preds = ((X[va] - mu) / scale) @ path.T + ym
        losses.append(np.average((y[va, None] - preds) ** 2, axis=0, weights=weights[va]))
    mean_losses = np.asarray(losses).mean(axis=0)
    best_idx = int(np.argmin(mean_losses))

    full_path, _, _, _, amax = _lasso_path_fit(X, y, weights, ratios)
    beta = full_path[best_idx]
    raw_fields = [var for var, coef in zip(candidate_vars, beta) if abs(coef) > 1e-8]
    if enforce_hierarchy and "Age_Centered_Sq" in raw_fields and "Age" not in raw_fields:
        selected = _ordered([*raw_fields, "Age"], candidate_vars)
    else:
        selected = _ordered(raw_fields, candidate_vars)

    return selected, {
        "alpha_ratio": float(ratios[best_idx]),
        "alpha_full_sample": float(amax * ratios[best_idx]),
        "weighted_CV_MSE": float(mean_losses[best_idx]),
        "raw_fields": raw_fields,
        "selected": selected,
    }


def run_seven_method_selection(
    df: pd.DataFrame,
    y: np.ndarray,
    candidate_vars: Sequence[str],
    weights: np.ndarray,
    *,
    seed: int,
    enforce_hierarchy: bool = True,
    ic_mode: str = "loglik",
    lasso_mode: str = "inner_weighted",
    enter_p: float = 0.05,
    remove_p: float = 0.10,
) -> SelectionResult:
    """在冻结权重下执行七种变量筛选并去重生成候选模型集合。"""
    y_arr = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / np.mean(w)
    candidates = list(candidate_vars)
    n = len(y_arr)

    fit_cache: dict[tuple[str, ...], object] = {}

    def fixed_fit(fields: Sequence[str]):
        key = tuple(_ordered(fields, candidates))
        if key not in fit_cache:
            fit_cache[key] = fit_linear_model(df, y_arr, key, weights=w, robust=False)
        return fit_cache[key]

    full_fit = fixed_fit(candidates)
    sigma2_full = float(np.sum(w * np.asarray(full_fit.resid) ** 2) / full_fit.df_resid)

    # 1. 全子集穷举
    subset_rows = []
    for k in range(1, len(candidates) + 1):
        for combo in itertools.combinations(candidates, k):
            if enforce_hierarchy and not check_age_hierarchy(combo):
                continue
            fit = fixed_fit(combo)
            met = compute_fit_metrics(fit, y_arr, w, ic_mode=ic_mode)
            cp = met["SSE_w"] / sigma2_full - n + 2 * (k + 1)
            subset_rows.append(
                {
                    "fields": combo,
                    "variables": " + ".join(combo),
                    **met,
                    "Cp_approx": float(cp),
                }
            )
    subsets_df = pd.DataFrame(subset_rows)
    best_adj = min(subset_rows, key=lambda r: (-r["weighted_adj_R2"], r["k"], r["fields"]))
    best_aic = min(subset_rows, key=lambda r: (r["AIC"], r["k"], r["fields"]))
    best_bic = min(subset_rows, key=lambda r: (r["BIC"], r["k"], r["fields"]))

    # 2. 偏 F 检验（前进、后退、双向）
    def partial_f(small: Sequence[str], large: Sequence[str]) -> tuple[float, float]:
        a = fixed_fit(small)
        b = fixed_fit(large)
        q = len(large) - len(small)
        rss_a = float(np.sum(w * np.asarray(a.resid) ** 2))
        rss_b = float(np.sum(w * np.asarray(b.resid) ** 2))
        f_stat = max(0.0, (rss_a - rss_b) / q / (rss_b / b.df_resid))
        return float(stats.f.sf(f_stat, q, b.df_resid)), float(f_stat)

    trace_rows: list[dict[str, object]] = []

    def run_stepwise(method: str) -> tuple[str, ...]:
        selected = candidates.copy() if method == "后退法" else []
        for step in range(100):
            changed = False
            if method != "后退法":
                choices = []
                for var in candidates:
                    if var in selected:
                        continue
                    proposed = [*selected, var]
                    if enforce_hierarchy and not check_age_hierarchy(proposed):
                        continue
                    p_val, f_stat = partial_f(selected, proposed)
                    choices.append((p_val, candidates.index(var), var, f_stat))
                if choices:
                    p_val, _, var, f_stat = min(choices)
                    if p_val < enter_p:
                        selected = _ordered([*selected, var], candidates)
                        changed = True
                        trace_rows.append(
                            {
                                "method": method,
                                "step": step + 1,
                                "action": "enter",
                                "variable": var,
                                "partial_F": f_stat,
                                "p": p_val,
                            }
                        )
            if method != "前进法":
                while selected:
                    choices = []
                    for var in selected:
                        remaining = [x for x in selected if x != var]
                        if enforce_hierarchy and not check_age_hierarchy(remaining):
                            continue
                        p_val, f_stat = partial_f(remaining, selected)
                        choices.append((p_val, -candidates.index(var), var, f_stat))
                    if not choices:
                        break
                    p_val, _, var, f_stat = max(choices)
                    if p_val <= remove_p:
                        break
                    selected.remove(var)
                    changed = True
                    trace_rows.append(
                        {
                            "method": method,
                            "step": step + 1,
                            "action": "remove",
                            "variable": var,
                            "partial_F": f_stat,
                            "p": p_val,
                        }
                    )
                    if method == "后退法":
                        break
            if not changed:
                return tuple(_ordered(selected, candidates))
        raise RuntimeError(f"逐步回归未收敛：{method}")

    # 3. 加权 Lasso
    X_all = df[candidates].to_numpy(dtype=float)
    if lasso_mode == "lassocv":
        lasso_vars, lasso_info = _run_weighted_lasso_cv(X_all, y_arr, w, candidates, seed)
    elif lasso_mode == "inner_weighted":
        lasso_vars, lasso_info = _run_weighted_lasso_inner(
            X_all, y_arr, w, candidates, seed, enforce_hierarchy
        )
    else:
        raise ValueError(f"未知 lasso_mode: {lasso_mode}")

    selected_by_method: dict[str, tuple[str, ...]] = {
        "全子集_加权调整R2": tuple(best_adj["fields"]),
        "全子集_AIC": tuple(best_aic["fields"]),
        "全子集_BIC": tuple(best_bic["fields"]),
        "前进法": run_stepwise("前进法"),
        "后退法": run_stepwise("后退法"),
        "双向法": run_stepwise("双向法"),
        "加权Lasso": tuple(_ordered(lasso_vars, candidates)),
    }

    # 汇总七种方法对比表
    comp_rows = []
    for method, fields in selected_by_method.items():
        fit = fixed_fit(fields)
        met = compute_fit_metrics(fit, y_arr, w, ic_mode=ic_mode)
        comp_rows.append({"method": method, "variables": " + ".join(fields), **met})
    method_comp_df = pd.DataFrame(comp_rows)

    freq_df = pd.DataFrame(
        [
            {
                "variable": var,
                "selected_count_of_7": sum(var in f for f in selected_by_method.values()),
            }
            for var in candidates
        ]
    )

    # 去重生成有序候选模型集合（按变量数升序、字段字典序稳定排序）
    unique_sets = sorted(set(selected_by_method.values()), key=lambda t: (len(t), t))
    unique_candidates = {f"M{idx}": list(fields) for idx, fields in enumerate(unique_sets, start=1)}

    return SelectionResult(
        all_subsets=subsets_df,
        selected_by_method=selected_by_method,
        method_comparison=method_comp_df,
        variable_frequency=freq_df,
        stepwise_trace=pd.DataFrame(trace_rows),
        lasso_info=lasso_info,
        unique_candidates=unique_candidates,
    )
