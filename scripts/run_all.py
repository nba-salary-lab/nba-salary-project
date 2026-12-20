"""一键运行全部研究流水线，将所有三线表数据与高清图表落盘到 outputs/。

用法示例：
    python scripts/run_all.py                  # 运行全部 Stage 2a–4.5
    python scripts/run_all.py --stages 2a 2b 3 # 仅运行指定阶段
    python scripts/run_all.py --skip-boot      # 跳过 Stage 4.1 的 500 次分位数 Bootstrap（快速调试）
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from nba_salary.incremental import run_incremental_test
from nba_salary.linear_pipeline import (
    STAGE_2A_CONFIG,
    STAGE_2B_CONFIG,
    run_linear_pipeline,
)
from nba_salary.nonlinear import run_nonlinear_stage
from nba_salary.plotting import (
    plot_cross_correlation_heatmaps,
    plot_gamlss_diagnostics,
    plot_gamlss_scale_ratio,
    plot_gamlss_smooth_effects,
    plot_influence_diagnostics,
    plot_paired_cv_comparison,
    plot_quantile_profiles,
    plot_residual_diagnostics,
    plot_robustness_summary,
    plot_shap_dependence,
    plot_shap_global_importance,
    plot_shap_interaction_matrix,
    plot_shap_waterfalls,
    plot_six_model_comparison,
)
from nba_salary.quantile import run_quantile_regression
from nba_salary.robustness import run_robustness_suite
from nba_salary.tree_shap import run_xgboost_shap


def _save_csv(df, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def run_stage_2a(df, tables_dir: Path, figures_dir: Path):
    print("\n[Stage 2a] 传统统计量回归九步流水线...")
    res = run_linear_pipeline(df, STAGE_2A_CONFIG)
    _save_csv(res.full_ols_coef, tables_dir / "2a_ols_9var_coef.csv")
    _save_csv(res.full_wls_coef, tables_dir / "2a_wls_9var_coef.csv")
    _save_csv(res.selection.method_comparison, tables_dir / "2a_selection_7methods.csv")
    _save_csv(res.candidate_summary, tables_dir / "2a_candidates_summary.csv")
    _save_csv(res.cv_summary, tables_dir / "2a_cv_summary.csv", index=True)
    _save_csv(res.final_coef, tables_dir / "2a_final_m1_coef.csv")
    _save_csv(res.final_effect_pct, tables_dir / "2a_final_m1_effects.csv")
    _save_csv(res.influence_table, tables_dir / "2a_influence_table.csv")
    _save_csv(res.sensitivity_summary, tables_dir / "2a_loo_sensitivity.csv")

    plot_residual_diagnostics(res, figures_dir / "2a_01_residual_diagnostics.png")
    plot_influence_diagnostics(res, figures_dir / "2a_02_influence_diagnostics.png")
    print(
        f"  完成：最终模型 {res.final_model_id} = {res.final_features}, "
        f"CV RMSE = {res.cv_summary.loc[res.final_model_id, ('RMSE', 'mean')]:.4f}, "
        f"HC3 RESET Chi2 = {res.final_reset_test['Chi2']:.4f} (p = {res.final_reset_test['p']:.6f})"
    )
    return res


def run_stage_2b(df, tables_dir: Path, figures_dir: Path):
    print("\n[Stage 2b] 高阶统计量回归九步流水线...")
    res = run_linear_pipeline(df, STAGE_2B_CONFIG)
    _save_csv(res.full_ols_coef, tables_dir / "2b_ols_12var_coef.csv")
    _save_csv(res.full_wls_coef, tables_dir / "2b_wls_12var_coef.csv")
    _save_csv(res.selection.method_comparison, tables_dir / "2b_selection_7methods.csv")
    _save_csv(res.candidate_summary, tables_dir / "2b_candidates_summary.csv")
    _save_csv(res.cv_summary, tables_dir / "2b_cv_summary.csv", index=True)
    _save_csv(res.final_coef, tables_dir / "2b_final_m1_coef.csv")
    _save_csv(res.final_effect_pct, tables_dir / "2b_final_m1_effects.csv")
    _save_csv(res.influence_table, tables_dir / "2b_influence_table.csv")
    _save_csv(res.sensitivity_summary, tables_dir / "2b_loo_sensitivity.csv")

    plot_residual_diagnostics(res, figures_dir / "2b_01_residual_diagnostics.png")
    plot_influence_diagnostics(res, figures_dir / "2b_02_influence_diagnostics.png")
    print(f"  完成：最终模型 {res.final_model_id} = {res.final_features}, CV RMSE = {res.cv_summary.loc[res.final_model_id, ('RMSE', 'mean')]:.4f}")
    return res


def run_stage_3(df, tables_dir: Path, figures_dir: Path):
    print("\n[Stage 3] 高阶统计量增量信息检验...")
    res = run_incremental_test(df)
    _save_csv(res.auxiliary_overlap, tables_dir / "3_auxiliary_overlap.csv")
    _save_csv(res.ols_fit_table, tables_dir / "3_ols_nested_fit.csv", index=True)
    _save_csv(res.ols_incremental_tests, tables_dir / "3_ols_incremental_wald.csv", index=True)
    _save_csv(res.coef_C_advanced, tables_dir / "3_coef_C_advanced.csv")
    _save_csv(res.combined_vif, tables_dir / "3_combined_vif.csv")
    _save_csv(res.cv_ols_paired_5, tables_dir / "3_cv_ols_paired_5var.csv")
    _save_csv(res.cv_ols_paired_9, tables_dir / "3_cv_ols_paired_9var.csv")
    _save_csv(res.wls_incremental_tests, tables_dir / "3_wls_incremental_wald.csv", index=True)
    _save_csv(res.coef_C_wls_advanced, tables_dir / "3_coef_C_wls_advanced.csv")
    _save_csv(res.cv_wls_paired_5, tables_dir / "3_cv_wls_paired_5var.csv")

    plot_cross_correlation_heatmaps(res, figures_dir / "3_01_cross_correlation.png")
    plot_paired_cv_comparison(res, figures_dir / "3_02_paired_cv_comparison.png")
    p_wald = res.ols_incremental_tests.loc["A -> C", "p"]
    print(f"  完成：A->C 联合 Wald p = {p_wald:.5f}, 偏 R² = {res.ols_incremental_tests.loc['A -> C', 'partial_R2']*100:.2f}%")
    return res


def run_stage_4_1(df, tables_dir: Path, figures_dir: Path, run_bootstrap: bool = True):
    print("\n[Stage 4.1] 条件分位数回归与配对 Bootstrap...")
    res = run_quantile_regression(df, run_bootstrap=run_bootstrap)
    _save_csv(res.model_summary, tables_dir / "4_1_qr_model_summary.csv")
    _save_csv(res.coef_table, tables_dir / "4_1_qr_coef_table.csv")
    _save_csv(res.coef_wide, tables_dir / "4_1_qr_coef_wide.csv", index=True)
    _save_csv(res.mean_vs_median, tables_dir / "4_1_qr_mean_vs_median.csv", index=True)
    _save_csv(res.effect_table, tables_dir / "4_1_qr_representative_effects.csv")
    if run_bootstrap:
        _save_csv(res.bootstrap_diff, tables_dir / "4_1_qr_bootstrap_diff.csv")

    plot_quantile_profiles(res, figures_dir / "4_1_01_quantile_profiles.png")
    print(f"  完成：5 分位拟合完毕，Bootstrap 有效 {res.boot_valid} / 失败 {res.boot_failed}")
    return res


def run_stage_4_2_to_4_4(df, tables_dir: Path, figures_dir: Path):
    print("\n[Stage 4.2–4.4] GAM / GAMLSS、XGBoost-TreeSHAP 与六模型统一对比...")
    nl_res = run_nonlinear_stage(df)
    _save_csv(nl_res.inference.scale_inference, tables_dir / "4_2_gamlss_scale_inference.csv")
    _save_csv(nl_res.inference.nonlinear_tests, tables_dir / "4_2_gamlss_nonlinear_wald.csv")
    _save_csv(nl_res.cv_mean, tables_dir / "4_2_five_model_cv_mean.csv", index=True)
    _save_csv(nl_res.cv_std, tables_dir / "4_2_five_model_cv_std.csv", index=True)

    plot_gamlss_smooth_effects(df, nl_res, figures_dir / "4_2_01_gamlss_smooth_effects.png")
    plot_gamlss_scale_ratio(df, nl_res, figures_dir / "4_2_02_gamlss_scale_ratio.png")
    plot_gamlss_diagnostics(df, nl_res, figures_dir / "4_2_03_gamlss_diagnostics.png")

    xgb_res = run_xgboost_shap(
        df, splits=nl_res.splits, stat_cv_per_repeat=nl_res.cv_per_repeat
    )
    _save_csv(xgb_res.global_importance, tables_dir / "4_3_shap_global_importance.csv")
    _save_csv(xgb_res.interaction_importance, tables_dir / "4_3_shap_interaction_importance.csv")
    _save_csv(xgb_res.case_players, tables_dir / "4_3_shap_case_players.csv")
    _save_csv(xgb_res.case_attribution_detail, tables_dir / "4_3_shap_case_detail.csv")
    if xgb_res.six_model_comparison is not None:
        _save_csv(xgb_res.six_model_comparison, tables_dir / "4_4_six_model_comparison.csv", index=True)

    plot_shap_global_importance(df, xgb_res, figures_dir / "4_3_01_shap_global_importance.png")
    plot_shap_dependence(df, xgb_res, figures_dir / "4_3_02_shap_dependence.png")
    plot_shap_interaction_matrix(xgb_res, figures_dir / "4_3_03_shap_interaction_matrix.png")
    plot_shap_waterfalls(xgb_res, figures_dir / "4_3_04_shap_waterfalls.png")
    plot_six_model_comparison(xgb_res, figures_dir / "4_4_01_six_model_comparison.png")

    print(
        f"  完成：GAM RMSE = {nl_res.cv_mean.loc['GAM', 'RMSE']:.6f}, "
        f"GAMLSS MAE = {nl_res.cv_mean.loc['GAMLSS', 'MAE']:.6f}, "
        f"XGBoost RMSE = {xgb_res.six_model_comparison.loc['XGBoost', 'RMSE']:.6f}"
    )
    return nl_res, xgb_res


def run_stage_4_5(df, nl_res, xgb_res, qr_res, tables_dir: Path, figures_dir: Path):
    print("\n[Stage 4.5] 四项灵敏度分析与稳健性检验...")
    res = run_robustness_suite(df, nl_res, xgb_res, qr_res)
    _save_csv(res.sample_trim_summary, tables_dir / "4_5a_sample_trim_summary.csv", index=True)
    _save_csv(res.qr_trim_comparison, tables_dir / "4_5a_qr_trim_comparison.csv")
    _save_csv(res.age2_cv_summary, tables_dir / "4_5b_age2_cv_summary.csv", index=True)
    _save_csv(res.qr_age2_comparison, tables_dir / "4_5b_qr_age2_comparison.csv")
    _save_csv(res.spline_df_summary, tables_dir / "4_5c_spline_df_summary.csv", index=True)
    _save_csv(res.xgb_depth_summary, tables_dir / "4_5d_xgb_depth_summary.csv", index=True)
    _save_csv(res.xgb_depth_ranks, tables_dir / "4_5d_xgb_depth_ranks.csv", index=True)
    _save_csv(res.xgb_rank_corr, tables_dir / "4_5d_xgb_rank_corr.csv")

    plot_robustness_summary(res, figures_dir / "4_5_01_robustness_summary.png")
    min_rho = float(res.xgb_rank_corr["Spearman_rho"].min())
    print(f"  完成：每折平均截尾 {res.avg_trimmed_per_fold:.1f} 人，树深 SHAP 秩相关最小为 {min_rho:.4f}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA 2025-26 球员薪资回归研究全流水线")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["2a", "2b", "3", "4.1", "4.2-4.4", "4.5"],
        choices=["2a", "2b", "3", "4.1", "4.2-4.4", "4.5"],
        help="要运行的阶段列表（默认全部运行）",
    )
    parser.add_argument("--skip-boot", action="store_true", help="跳过 Stage 4.1 的 500 次 Bootstrap")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tables_dir, figures_dir = ensure_output_dirs()

    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        print(f"已加载干净数据集：{df.shape}，SHA-256 校验通过。")

        stages = set(args.stages)
        if "2a" in stages:
            run_stage_2a(df, tables_dir, figures_dir)
        if "2b" in stages:
            run_stage_2b(df, tables_dir, figures_dir)
        if "3" in stages:
            run_stage_3(df, tables_dir, figures_dir)

        qr_res = None
        if "4.1" in stages or "4.5" in stages:
            qr_res = run_stage_4_1(df, tables_dir, figures_dir, run_bootstrap=not args.skip_boot)

        nl_res = xgb_res = None
        if "4.2-4.4" in stages or "4.5" in stages:
            nl_res, xgb_res = run_stage_4_2_to_4_4(df, tables_dir, figures_dir)

        if "4.5" in stages:
            assert nl_res is not None and xgb_res is not None and qr_res is not None
            run_stage_4_5(df, nl_res, xgb_res, qr_res, tables_dir, figures_dir)

    print(f"\n全部选定阶段执行完毕，总耗时 {time.perf_counter() - t0:.1f} 秒。")
    print(f"表格输出目录：{tables_dir}")
    print(f"图表输出目录：{figures_dir}")


if __name__ == "__main__":
    main()
