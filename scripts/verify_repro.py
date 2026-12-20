"""全流水线数值自检脚本：核对各阶段关键实证指标与模型一致性。

直接运行：
    python scripts/verify_repro.py
"""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.incremental import run_incremental_test
from nba_salary.linear_pipeline import (
    STAGE_2A_CONFIG,
    STAGE_2B_CONFIG,
    run_linear_pipeline,
)
from nba_salary.nonlinear import run_nonlinear_stage
from nba_salary.quantile import run_quantile_regression
from nba_salary.robustness import run_robustness_suite
from nba_salary.tree_shap import run_xgboost_shap


def check(name: str, actual: float, expected: float, tol: float = 1e-4) -> None:
    diff = abs(float(actual) - float(expected))
    status = "PASS" if diff <= tol else "FAIL"
    print(f"[{status}] {name:<42s} actual={actual:.6f}  expected={expected:.6f}  diff={diff:.2e}")
    if diff > tol:
        raise AssertionError(f"数值不一致：{name} (actual={actual}, expected={expected}, tol={tol})")


def main() -> None:
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()

        print("\n=== Stage 2a（传统统计量回归）===")
        res_2a = run_linear_pipeline(df, STAGE_2A_CONFIG)
        assert res_2a.final_features == ["Age", "eFG%", "avg_PTS", "avg_TRB", "MPG"]
        check("2a 9-var OLS R2", res_2a.full_ols_metrics["ordinary_R2"], 0.5058, tol=1e-4)
        check("2a 9-var WLS weighted_adj_R2", res_2a.full_wls_metrics["weighted_adj_R2"], 0.5874, tol=1e-4)
        w9_p = res_2a.full_wls_coef.set_index("variable")["p"]
        check("2a 9-var WLS t(421) p avg_BLK", w9_p["avg_BLK"], 0.207361, tol=1e-5)
        check("2a 9-var WLS t(421) p avg_TRB", w9_p["avg_TRB"], 0.027957, tol=1e-5)
        check("2a 9-var WLS t(421) p Age2", w9_p["Age_Centered_Sq"], 0.021821, tol=1e-5)
        c2a = res_2a.candidate_summary.set_index("model")
        check("2a M1 loglik AIC", c2a.loc["M1", "AIC"], 1125.2001, tol=1e-3)
        check("2a M1 loglik BIC", c2a.loc["M1", "BIC"], 1149.5967, tol=1e-3)
        check("2a M1 Spearman bonf min p", c2a.loc["M1", "Spearman_bonf_min_p"], 1.0000, tol=1e-4)
        check("2a M2 Spearman bonf min p", c2a.loc["M2", "Spearman_bonf_min_p"], 0.0282, tol=2e-4)
        check("2a M1 HC3 RESET Chi2", res_2a.final_reset_test["Chi2"], 13.883413, tol=1e-4)
        check("2a M1 HC3 RESET p", res_2a.final_reset_test["p"], 0.000967, tol=1e-5)
        check("2a M1 CV RMSE", res_2a.cv_summary.loc[res_2a.final_model_id, ("RMSE", "mean")], 0.956310, tol=1e-4)
        check("2a M1 CV MAE", res_2a.cv_summary.loc[res_2a.final_model_id, ("MAE", "mean")], 0.694715, tol=1e-4)
        check("2a M1 CV R2", res_2a.cv_summary.loc[res_2a.final_model_id, ("R2", "mean")], 0.488732, tol=1e-4)
        m1_c = res_2a.final_coef.set_index("variable")["coef"]
        check("2a M1 coef Age", m1_c["Age"], 0.077832, tol=1e-4)
        check("2a M1 coef eFG%", m1_c["eFG%"], -2.083472, tol=1e-4)
        check("2a M1 coef avg_PTS", m1_c["avg_PTS"], 2.456157, tol=1e-4)
        check("2a M1 coef avg_TRB", m1_c["avg_TRB"], 1.763364, tol=1e-4)
        check("2a M1 coef MPG", m1_c["MPG"], 0.080545, tol=1e-4)

        print("\n=== Stage 2b（高阶统计量回归）===")
        res_2b = run_linear_pipeline(df, STAGE_2B_CONFIG)
        assert res_2b.final_features == ["DWS", "STL%", "USG%", "Age"]
        check("2b 12-var OLS R2", res_2b.full_ols_metrics["ordinary_R2"], 0.477708, tol=1e-4)
        check("2b M1 CV RMSE", res_2b.cv_summary.loc[res_2b.final_model_id, ("RMSE", "mean")], 0.990070, tol=1e-4)
        check("2b M1 CV MAE", res_2b.cv_summary.loc[res_2b.final_model_id, ("MAE", "mean")], 0.723226, tol=1e-4)
        check("2b M1 CV R2", res_2b.cv_summary.loc[res_2b.final_model_id, ("R2", "mean")], 0.451992, tol=1e-4)
        b_c = res_2b.final_coef.set_index("variable")["coef"]
        check("2b M1 coef DWS", b_c["DWS"], 0.415896, tol=1e-4)
        check("2b M1 coef STL%", b_c["STL%"], -0.207128, tol=1e-4)
        check("2b M1 coef USG%", b_c["USG%"], 0.104607, tol=1e-4)
        check("2b M1 coef Age", b_c["Age"], 0.089010, tol=1e-4)

        print("\n=== Stage 3（高阶统计量增量检验）===")
        res_3 = run_incremental_test(df)
        check("3 OLS A R2", res_3.ols_fit_table.loc["A", "R2"], 0.5022, tol=2e-4)
        check("3 OLS C R2", res_3.ols_fit_table.loc["C", "R2"], 0.5415, tol=2e-4)
        check("3 A->C partial R2", res_3.ols_incremental_tests.loc["A -> C", "partial_R2"], 0.0789, tol=2e-4)
        check("3 A->C Wald p", res_3.ols_incremental_tests.loc["A -> C", "p"], 0.00178, tol=2e-4)
        assert np.issubdtype(res_3.ols_incremental_tests["p"].dtype, np.floating), "ols_incremental_tests 数值列应为浮点型"
        assert np.issubdtype(res_3.wls_incremental_tests["p"].dtype, np.floating), "wls_incremental_tests 数值列应为浮点型"
        assert (res_3.coef_C_advanced["Holm_p"] >= 0.05).all(), "OLS+HC3 Holm 校正后不应有单项高阶指标显著"
        wls_c_holm = res_3.coef_C_wls_advanced.set_index("variable")["Holm_p"]
        check("3 WLS C STL% Holm p", wls_c_holm["STL%"], 0.02694, tol=1e-4)
        assert int((wls_c_holm < 0.05).sum()) == 1, "FGLS-WLS+HC3 合并模型 C 经 Holm 校正后应仅有 STL% 一项显著"
        p5 = res_3.cv_ols_paired_5.set_index("metric")["diff_mean"]
        check("3 CV OLS C-A RMSE diff", p5["RMSE"], -0.0130, tol=5e-4)
        check("3 CV OLS C-A MAE diff", p5["MAE"], 0.0019, tol=5e-4)

        print("\n=== Stage 4.1（条件分位数回归）===")
        res_4 = run_quantile_regression(df, run_bootstrap=True)
        check("4.1 QR MPG tau=0.10", res_4.coef_wide.loc["MPG", 0.10], 0.11247, tol=5e-4)
        check("4.1 QR MPG tau=0.50", res_4.coef_wide.loc["MPG", 0.50], 0.07161, tol=5e-4)
        check("4.1 QR MPG tau=0.90", res_4.coef_wide.loc["MPG", 0.90], 0.06631, tol=5e-4)
        check("4.1 QR avg_PTS tau=0.10", res_4.coef_wide.loc["avg_PTS", 0.10], 3.12801, tol=5e-4)
        check("4.1 QR avg_PTS tau=0.90", res_4.coef_wide.loc["avg_PTS", 0.90], 1.73148, tol=5e-4)
        assert not res_4.bootstrap_diff["excludes_zero"].any(), "5个Bootstrap差值区间均应含0"

        print("\n=== Stage 4.2–4.4（GAM / GAMLSS、XGBoost-TreeSHAP 与六模型对比）===")
        res_nl = run_nonlinear_stage(df)
        check("4.4 OLS CV RMSE", res_nl.cv_mean.loc["OLS", "RMSE"], 0.958504, tol=1e-4)
        check("4.4 FGLS-WLS CV RMSE", res_nl.cv_mean.loc["FGLS-WLS", "RMSE"], 0.956310, tol=1e-4)
        check("4.4 FGLS-WLS CV NLL", res_nl.cv_mean.loc["FGLS-WLS", "NLL"], 1.321851, tol=1e-4)
        check("4.4 FGLS-WLS CV Coverage90", res_nl.cv_mean.loc["FGLS-WLS", "Coverage90"], 0.925754, tol=1e-4)
        check("4.4 FGLS-WLS CV Width90", res_nl.cv_mean.loc["FGLS-WLS", "Width90"], 2.961594, tol=1e-4)
        check("4.4 GAM CV RMSE", res_nl.cv_mean.loc["GAM", "RMSE"], 0.943127, tol=1e-4)
        check("4.4 GAM CV R2", res_nl.cv_mean.loc["GAM", "R2"], 0.502721, tol=1e-4)
        check("4.4 GAMLSS CV RMSE", res_nl.cv_mean.loc["GAMLSS", "RMSE"], 0.944420, tol=1e-4)
        check("4.4 GAMLSS CV MAE", res_nl.cv_mean.loc["GAMLSS", "MAE"], 0.677947, tol=1e-4)
        check("4.4 GAMLSS-Score CV RMSE", res_nl.cv_mean.loc["GAMLSS-Score", "RMSE"], 0.945956, tol=1e-4)

        sc = res_nl.inference.scale_inference.set_index("Variable")
        check("4.2 GAMLSS MPG gamma", sc.loc["MPG", "Gamma"], -0.204308, tol=1e-4)
        check("4.2 GAMLSS MPG scale ratio", sc.loc["MPG", "Scale Ratio"], 0.815211, tol=1e-4)
        check("4.2 GAMLSS MPG scale p", sc.loc["MPG", "P-value"], 0.001554, tol=1e-4)
        nl_t = res_nl.inference.nonlinear_tests.set_index("Variable")
        check("4.2 Age nonlinear Holm p", nl_t.loc["Age", "Holm P-value"], 0.00003, tol=1e-4)

        res_xgb = run_xgboost_shap(df, splits=res_nl.splits, stat_cv_per_repeat=res_nl.cv_per_repeat)
        check("4.4 XGBoost CV RMSE", res_xgb.six_model_comparison.loc["XGBoost", "RMSE"], 0.949295, tol=1e-4)
        check("4.4 XGBoost CV MAE", res_xgb.six_model_comparison.loc["XGBoost", "MAE"], 0.685723, tol=1e-4)
        check("4.4 XGBoost CV R2", res_xgb.six_model_comparison.loc["XGBoost", "R2"], 0.496165, tol=1e-4)
        imp = res_xgb.global_importance.set_index("Feature")["Mean Absolute SHAP"]
        check("4.3 SHAP MPG", imp["MPG"], 0.562726, tol=1e-4)
        check("4.3 SHAP Age", imp["Age"], 0.325318, tol=1e-4)
        check("4.3 SHAP avg_PTS", imp["avg_PTS"], 0.286935, tol=1e-4)
        top_inter = res_xgb.interaction_importance.iloc[0]
        assert {top_inter["Feature 1"], top_inter["Feature 2"]} == {"avg_PTS", "MPG"}
        check("4.3 SHAP top interaction avg_PTS x MPG", top_inter["Mean Absolute Interaction"], 0.083668, tol=1e-4)
        assert list(res_xgb.case_players["Player"]) == [
            "Jalen Pickett",
            "Patrick Williams",
            "Nick Smith Jr.",
        ], f"代表性球员案例不符：{list(res_xgb.case_players['Player'])}"
        cases = res_xgb.case_players.set_index("Player")
        check("4.3 Case Jalen Pickett pred", cases.loc["Jalen Pickett", "Predicted LogSalary"], 5.401347, tol=1e-4)
        check("4.3 Case Patrick Williams pred", cases.loc["Patrick Williams", "Predicted LogSalary"], 5.356823, tol=1e-4)
        check("4.3 Case Nick Smith Jr. pred", cases.loc["Nick Smith Jr.", "Predicted LogSalary"], 5.554352, tol=1e-4)

        print("\n=== Stage 4.5（四项稳健性检验）===")
        res_6 = run_robustness_suite(df, res_nl, res_xgb, res_4)
        check("4.5(a) GAM trim RMSE change", res_6.sample_trim_summary.loc["GAM", "RMSE Change"], 0.00497, tol=5e-4)
        check("4.5(a) XGBoost trim RMSE change", res_6.sample_trim_summary.loc["XGBoost", "RMSE Change"], 0.01156, tol=1e-4)
        check("4.5(b) WLS+Age2 RMSE", res_6.age2_cv_summary.loc[("FGLS-WLS", "加入年龄平方项"), "RMSE"], 0.961554, tol=1e-4)
        check("4.5(c) GAM df=5 RMSE", res_6.spline_df_summary.loc[(5, "GAM"), "RMSE"], 0.94242, tol=1e-4)
        check("4.5(d) XGB depth=1 RMSE", res_6.xgb_depth_summary.loc[1, "RMSE"], 0.955075, tol=1e-4)
        check("4.5(d) XGB depth=3 RMSE", res_6.xgb_depth_summary.loc[3, "RMSE"], 0.965448, tol=1e-4)
        assert np.allclose(res_6.xgb_rank_corr["Spearman_rho"].to_numpy(), 1.0)
        assert (
            res_6.xgb_depth_summary.loc[2, "RMSE"]
            < res_6.xgb_depth_summary.loc[1, "RMSE"]
            < res_6.xgb_depth_summary.loc[3, "RMSE"]
        ), "树深度排序应满足 depth=2 < depth=1 < depth=3"

        print("\n全部 54 项核心指标校验通过（全流水线精度一致）。")


if __name__ == "__main__":
    main()
