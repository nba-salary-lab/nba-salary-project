"""单独运行 Stage 4.2–4.4：GAM / GAMLSS、XGBoost-TreeSHAP 与六模型统一对比。"""

from __future__ import annotations

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from run_all import run_stage_4_2_to_4_4


def main() -> None:
    tables_dir, figures_dir = ensure_output_dirs()
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        nl_res, xgb_res = run_stage_4_2_to_4_4(df, tables_dir, figures_dir)
    print("\n--- 六模型 10×5 折样本外预测对比 ---")
    print(xgb_res.six_model_comparison.round(6).to_string())
    print("\n--- GAMLSS 尺度参数稳健推断 ---")
    print(nl_res.inference.scale_inference.round(6).to_string(index=False))
    print("\n--- TreeSHAP 全局重要性 ---")
    print(xgb_res.global_importance.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
