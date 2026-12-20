"""单独运行 Stage 4.1：条件分位数回归与 0.25 vs 0.75 配对 Bootstrap 检验。"""

from __future__ import annotations

import argparse

from threadpoolctl import threadpool_limits

from _bootstrap import setup_src_path

setup_src_path()

from nba_salary import load_dataset
from nba_salary.config import ensure_output_dirs
from run_all import run_stage_4_1


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Stage 4.1 分位数回归")
    parser.add_argument("--skip-boot", action="store_true", help="跳过 500 次 Bootstrap")
    args = parser.parse_args()

    tables_dir, figures_dir = ensure_output_dirs()
    with threadpool_limits(limits=1, user_api="blas"):
        df = load_dataset()
        res = run_stage_4_1(df, tables_dir, figures_dir, run_bootstrap=not args.skip_boot)
    print("\n--- 五个条件分位点系数对照 ---")
    print(res.coef_wide.round(4).to_string())
    if not args.skip_boot:
        print("\n--- τ=0.25 与 τ=0.75 系数差配对 Bootstrap ---")
        print(res.bootstrap_diff.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
