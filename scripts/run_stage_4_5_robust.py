"""单独运行 Stage 4.5：四项灵敏度分析与稳健性检验。"""

from __future__ import annotations

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from nba_salary.nonlinear import run_nonlinear_stage
from nba_salary.quantile import run_quantile_regression
from nba_salary.tree_shap import run_xgboost_shap
from run_all import run_stage_4_5


def main() -> None:
    tables_dir, figures_dir = ensure_output_dirs()
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        qr_res = run_quantile_regression(df, run_bootstrap=False)
        nl_res = run_nonlinear_stage(df)
        xgb_res = run_xgboost_shap(
            df, splits=nl_res.splits, stat_cv_per_repeat=nl_res.cv_per_repeat, compute_interactions=False
        )
        res = run_stage_4_5(df, nl_res, xgb_res, qr_res, tables_dir, figures_dir)
    print("\n--- (a) 截尾敏感性（全六模型）---")
    print(res.sample_trim_summary.round(5).to_string())
    print("\n--- (c) 样条自由度敏感性 ---")
    print(res.spline_df_summary.round(5).to_string())
    print("\n--- (d) XGBoost 树深度敏感性 ---")
    print(res.xgb_depth_summary.round(6).to_string())


if __name__ == "__main__":
    main()
