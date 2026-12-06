"""单独运行 Stage 3：高阶统计量增量信息检验。"""

from __future__ import annotations

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from run_all import run_stage_3


def main() -> None:
    tables_dir, figures_dir = ensure_output_dirs()
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        res = run_stage_3(df, tables_dir, figures_dir)
    print("\n--- OLS + HC3 嵌套增量联合 Wald 检验 ---")
    print(res.ols_incremental_tests.to_string())
    print("\n--- 50 折配对折外验证（A -> C）---")
    print(res.cv_ols_paired_5.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
