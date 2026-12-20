"""单独运行 Stage 2b：高阶统计量回归九步流水线。"""

from __future__ import annotations

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from run_all import run_stage_2b


def main() -> None:
    tables_dir, figures_dir = ensure_output_dirs()
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        res = run_stage_2b(df, tables_dir, figures_dir)
    print("\n--- 最终高阶四变量 M1 系数（WLS + HC3）---")
    print(res.final_coef.round(4).to_string(index=False))
    print("\n--- 候选模型 10×5 折交叉验证汇总 ---")
    print(res.cv_summary.round(4).to_string())


if __name__ == "__main__":
    main()
