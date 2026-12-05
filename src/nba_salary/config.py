"""全局配置：路径、数据校验基准、特征池、随机种子与可视化主题。"""

from __future__ import annotations

from pathlib import Path
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from cycler import cycler

# ---------------------------------------------------------------------------
# 路径与输出目录
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "筛选后数据_2025-26薪资_431-v2.xlsx"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# ---------------------------------------------------------------------------
# 数据集基准
# ---------------------------------------------------------------------------
SHEET_NAME = "数据"
EXPECTED_N = 431
EXPECTED_COLS = 68
EXPECTED_SHA256 = "404a1145f73a1680aaec04bfec9b7190705a957fd8f86966d0e51437eeca6958"
Y_COL = "logSalary"

# ---------------------------------------------------------------------------
# 特征池定义
# ---------------------------------------------------------------------------
CORE_FEATURES = ["Age", "eFG%", "avg_PTS", "avg_TRB", "MPG"]

FULL_TRADITIONAL_FEATURES = [
    "Age",
    "eFG%",
    "avg_PTS",
    "avg_AST",
    "avg_TRB",
    "avg_STL",
    "avg_BLK",
    "MPG",
    "Age_Centered_Sq",
]

# 高阶路径 10 项高阶指标（不含年龄）
ADVANCED_FEATURES = [
    "OWS",
    "DWS",
    "TRB%",
    "AST%",
    "STL%",
    "BLK%",
    "TOV%",
    "USG%",
    "OBPM",
    "DBPM",
]

# 高阶路径 12 项候选池（10 项高阶指标 + 年龄与中心化年龄平方）
ADVANCED_CANDIDATES = [
    "OWS",
    "DWS",
    "TRB%",
    "AST%",
    "STL%",
    "BLK%",
    "TOV%",
    "USG%",
    "Age",
    "Age_Centered_Sq",
    "OBPM",
    "DBPM",
]

# ---------------------------------------------------------------------------
# 随机种子与重复交叉验证参数
# ---------------------------------------------------------------------------
RANDOM_SEED = 2026
ADVANCED_SEED = 20261130
QR_BOOT_SEED = 20261130
N_SPLITS = 5
N_REPEATS = 10
ALPHA = 0.05

# ---------------------------------------------------------------------------
# 创新方法默认超参数
# ---------------------------------------------------------------------------
QR_QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
QR_BOOT_B = 500
QR_BOOT_MAX_ITER = 20000

SPLINE_DF = 4
SMOOTH_FEATURES = ["Age", "avg_PTS", "MPG"]
SCALE_FEATURES = ["Age", "MPG"]

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 2,
    "learning_rate": 0.03,
    "min_child_weight": 10,
    "subsample": 0.85,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.1,
    "reg_lambda": 5.0,
    "tree_method": "hist",
    "nthread": 2,
    "seed": RANDOM_SEED,
}
XGB_NUM_ROUNDS = 200

# ---------------------------------------------------------------------------
# 统一可视化主题与配色
# ---------------------------------------------------------------------------
NAVY = "#17324D"
TEAL = "#287D8E"
BLUE = "#4378A4"
ORANGE = "#BF713F"
GRAY = "#667684"
LIGHT = "#DFE6EB"
PURPLE = "#807399"

MODEL_COLORS = {
    "OLS": GRAY,
    "FGLS-WLS": NAVY,
    "GAM": TEAL,
    "GAMLSS": BLUE,
    "GAMLSS-Score": PURPLE,
    "XGBoost": ORANGE,
}

CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "correlation", [BLUE, "#F9FAFB", ORANGE]
)

FEATURE_LABELS = {
    "Age": "Age (years)",
    "eFG%": "Effective FG%",
    "avg_PTS": "Points per minute",
    "avg_TRB": "Rebounds per minute",
    "MPG": "Minutes per game",
}


def configure_matplotlib() -> None:
    """配置统一的中文字体与科研出版级 Matplotlib 样式。"""
    for filename in ("msyh.ttc", "simhei.ttf"):
        font_path = Path("C:/Windows/Fonts") / filename
        if font_path.is_file():
            font_manager.fontManager.addfont(str(font_path))

    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk_fonts = [
        name
        for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
        if name in installed
    ]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": cjk_fonts + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.prop_cycle": cycler(color=[NAVY, TEAL, ORANGE, BLUE, PURPLE, GRAY]),
            "axes.edgecolor": "#B8C4CE",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def ensure_output_dirs() -> tuple[Path, Path]:
    """确保 outputs/tables 与 outputs/figures 目录存在。"""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return TABLES_DIR, FIGURES_DIR
