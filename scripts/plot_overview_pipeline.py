"""绘制报告图 1：2025–26 赛季 NBA 球员薪资回归分析技术路线图。

采用上下齐平的五列对称布局，严格对齐 Stage 1–5 新编号体系，确保主流程箭头清晰直连、无交叉绕行：
- 第一列（Stage 1 数据与探索）：数据清洗与构建 ↓ 描述性统计分析，共同对称分流至 Stage 2a 与 Stage 2b
- 第二列（Stage 2 双路径线性回归）：Stage 2a 与 Stage 2b 通过两条平行水平箭头直入全高 Stage 3
- 第三列（Stage 3 特征决策枢纽）：全高 Stage 3 卡片内嵌决策结论，通过三条平行水平箭头直入 Stage 4.1–4.3
- 第四列（Stage 4.1–4.3 拓展建模）：条件分位数回归、GAM/GAMLSS、XGBoost+TreeSHAP 经汇流总线进入 Stage 4.4
- 第五列（Stage 4.4–4.5 对比与稳健）：Stage 4.4 六模型折外对比 ↓ Stage 4.5 四项稳健性检验 ↓ 底部右侧 Stage 5 结论与应用
- 底部左侧（全流程模型诊断与质量控制）：以两条等长短虚线向上支撑第二、三列线性回归与增量检验
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from _bootstrap import setup_src_path

PROJECT_ROOT = setup_src_path()
from nba_salary.config import configure_matplotlib  # noqa: E402

OUT_PATH = PROJECT_ROOT / "report" / "figs" / "overview_pipeline.png"

# Palette aligned with report/main.tex and src/nba_salary/config.py
C_NAVY = "#17324D"
C_BLUE = "#4378A4"
C_ORANGE = "#BF713F"
C_TEAL = "#287D8E"
C_SLATE = "#475569"
C_TEXT = "#1E293B"
C_MUTED = "#556270"
C_CARD_BG = "#FFFFFF"
C_BORDER = "#CBD5E1"
C_STAGE_BG = "#F8FAFC"
C_STAGE_BORDER = "#DCE4EC"
C_CANVAS = "#FFFFFF"


def draw_card(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    header_color: str,
    lines: list[tuple[str, dict]],
    header_h: float = 0.48,
    border_color: str = C_BORDER,
    pad_top: float = 0.14,
    pad_bot: float = 0.14,
):
    """Draw a crisp rounded card with a solid colored header and evenly spaced body lines."""
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=C_CARD_BG,
        edgecolor=border_color,
        linewidth=1.15,
        zorder=3,
    )
    ax.add_patch(body)

    hdr_top = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=header_color,
        edgecolor=header_color,
        linewidth=0.8,
        zorder=4,
    )
    ax.add_patch(hdr_top)
    hdr_bot = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h * 0.45,
        boxstyle="square,pad=0.0",
        facecolor=header_color,
        edgecolor="none",
        zorder=4,
    )
    ax.add_patch(hdr_bot)

    ax.text(
        x + 0.14,
        y + h - header_h / 2.0,
        header,
        fontsize=9.3,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        ha="left",
        zorder=5,
    )

    inner_top = y + h - header_h - pad_top
    inner_bot = y + pad_bot
    n = len(lines)
    if n == 1:
        ys = [(inner_top + inner_bot) / 2.0]
    else:
        ys = [inner_top - i * (inner_top - inner_bot) / (n - 1) for i in range(n)]

    for (txt, style), ly in zip(lines, ys):
        y_pos = style.get("y", ly)
        ax.text(
            x + 0.14 + style.get("indent", 0.0),
            y_pos,
            txt,
            fontsize=style.get("size", 8.4),
            fontweight=style.get("weight", "normal"),
            color=style.get("color", C_TEXT),
            va="center",
            ha="left",
            zorder=5,
        )


def draw_seg(ax, p1: tuple[float, float], p2: tuple[float, float], color: str, lw: float = 1.75, ls: str = "-"):
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=6,
    )


def draw_arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str,
    lw: float = 1.75,
    ls: str = "-",
    head_length: float = 6.5,
    head_width: float = 4.0,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        shrinkA=0,
        shrinkB=0,
        zorder=7,
    )
    ax.add_patch(arr)


def main() -> None:
    configure_matplotlib()

    # Canvas 18.0 x 9.6 inches @ 205 dpi -> ~3690 x 1968 px (aspect ratio 1.875)
    fig, ax = plt.subplots(figsize=(18.0, 9.6), dpi=205)
    fig.patch.set_facecolor(C_CANVAS)
    ax.set_facecolor(C_CANVAS)
    ax.set_xlim(0.0, 18.0)
    ax.set_ylim(0.0, 9.6)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Header: Title, Subtitle, Legend
    # ------------------------------------------------------------------
    ax.text(
        0.40,
        9.14,
        "2025–26 赛季 NBA 球员薪资回归分析技术路线图",
        fontsize=19.8,
        fontweight="bold",
        color=C_NAVY,
        va="center",
        ha="left",
    )
    ax.text(
        0.40,
        8.68,
        "分析样本：431 名球员 × 68 字段   |   因变量：logSalary = ln(美元薪资 / 10,000)   |   统一评估：10 次重复 5 折交叉验证（折外误差）",
        fontsize=10.1,
        color=C_MUTED,
        va="center",
        ha="left",
    )

    legend_items = [
        (11.15, C_NAVY, "数据与稳健性"),
        (12.82, C_BLUE, "线性建模与诊断"),
        (14.68, C_ORANGE, "特征决策枢纽"),
        (16.32, C_TEAL, "拓展模型与结论"),
    ]
    for lx, lcol, ltxt in legend_items:
        ax.add_patch(
            FancyBboxPatch(
                (lx, 9.03),
                0.24,
                0.22,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor=lcol,
                edgecolor="none",
                zorder=3,
            )
        )
        ax.text(lx + 0.31, 9.14, ltxt, fontsize=9.5, color=C_MUTED, va="center", ha="left")

    ax.plot([0.40, 17.60], [8.38, 8.38], color="#E2E8F0", linewidth=1.0)

    # ------------------------------------------------------------------
    # Symmetric 5-Column Grid (Wide 0.625" gutters so every arrow breathes!)
    # ------------------------------------------------------------------
    col_w = 2.94
    gutter = 0.625
    xs = [0.40 + i * (col_w + gutter) for i in range(5)]  # 0.40 to 17.60 exact
    col_titles = [
        "Stage 1  数据与探索",
        "Stage 2  双路径线性回归",
        "Stage 3  特征决策枢纽",
        "Stage 4.1–4.3  拓展建模",
        "Stage 4.4–4.5  对比与稳健",
    ]
    for cx, ct in zip(xs, col_titles):
        ax.text(
            cx + col_w / 2.0,
            8.12,
            ct,
            fontsize=11.0,
            fontweight="bold",
            color=C_NAVY,
            va="center",
            ha="center",
        )

    # Main vertical zone: y = 2.75 .. 7.85 (height = 5.10, EXACT CENTER Y = 5.30!)
    Y_BOT = 2.75
    Y_TOP = 7.85
    Y_MID = (Y_BOT + Y_TOP) / 2.0  # 5.30 exact!

    # ------------------------------------------------------------------
    # Col 1: 数据与探索 (wrapped in subtle stage container so exit is cleanly at Y_MID)
    # ------------------------------------------------------------------
    stage1_pad_x = 0.09
    stage1_pad_y = 0.09
    ax.add_patch(
        FancyBboxPatch(
            (xs[0] - stage1_pad_x, Y_BOT - stage1_pad_y),
            col_w + 2 * stage1_pad_x,
            (Y_TOP - Y_BOT) + 2 * stage1_pad_y,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor=C_STAGE_BG,
            edgecolor=C_STAGE_BORDER,
            linewidth=1.0,
            linestyle="--",
            zorder=1,
        )
    )

    h_two = 2.34
    y_two_top = Y_TOP - h_two  # 5.51 (center 6.68)
    y_two_bot = Y_BOT          # 2.75 (center 3.92)
    yc_two_top = y_two_top + h_two / 2.0  # 6.68 (+1.38 from Y_MID)
    yc_two_bot = y_two_bot + h_two / 2.0  # 3.92 (-1.38 from Y_MID)

    draw_card(
        ax,
        xs[0],
        y_two_top,
        col_w,
        h_two,
        header="Stage 1  数据清洗与构建",
        header_color=C_NAVY,
        lines=[
            ("• 原始三表合并去重 → 582 人", {}),
            ("• 精准匹配 25–26 薪资 → 442 人", {}),
            ("• 剔除 MP < 100 样本（11 人）", {}),
            ("• 未做 3σ 删点，SHA-256 校验", {}),
            ("输出：431 × 68 干净数据集", {"weight": "bold", "color": C_NAVY}),
        ],
    )

    draw_card(
        ax,
        xs[0],
        y_two_bot,
        col_w,
        h_two,
        header="Stage 1  描述性统计分析",
        header_color=C_NAVY,
        lines=[
            ("• 15 张探索图，薪资右偏双峰", {}),
            ("  均值 11.96M vs 中位 6.02M", {"color": C_MUTED, "size": 8.0}),
            ("• 洛伦兹基尼系数 = 0.561", {}),
            ("• 年龄倒 U 曲线（29–31 岁峰）", {}),
            ("• Spearman：MPG 0.66 最强", {}),
        ],
    )

    # Internal Col 1 arrow: Ch 2 -> Ch 3
    draw_arrow(
        ax,
        (xs[0] + col_w / 2.0, y_two_top - 0.04),
        (xs[0] + col_w / 2.0, y_two_bot + h_two + 0.04),
        C_NAVY,
    )

    # ------------------------------------------------------------------
    # Col 2: 双路径线性回归 (exact same vertical centers 6.68 & 3.92!)
    # ------------------------------------------------------------------
    draw_card(
        ax,
        xs[1],
        y_two_top,
        col_w,
        h_two,
        header="Stage 2a  传统统计量回归",
        header_color=C_BLUE,
        lines=[
            ("• 9 项传统候选九步线性流程", {}),
            ("  OLS → FGLS-WLS → 7 选 → CV", {"color": C_MUTED, "size": 7.95}),
            ("• 最终入选 5 核心变量 M1：", {}),
            ("  Age, eFG%, avg_PTS, avg_TRB, MPG", {"size": 7.35}),
            ("CV：RMSE 0.9563 | R² 0.4887", {"weight": "bold", "color": C_BLUE, "size": 8.2}),
        ],
    )

    draw_card(
        ax,
        xs[1],
        y_two_bot,
        col_w,
        h_two,
        header="Stage 2b  高阶统计量回归",
        header_color=C_BLUE,
        lines=[
            ("• 10 高阶指标 + Age + Age²", {}),
            ("• 并行运行相同九步线性流程", {}),
            ("• BIC / 逐步法选中 4 变量：", {}),
            ("  DWS, STL%, USG%, Age", {"size": 8.15}),
            ("CV：RMSE 0.9901 | R² 0.4520", {"weight": "bold", "color": C_BLUE, "size": 8.2}),
        ],
    )

    # ------------------------------------------------------------------
    # Col 3: 特征决策枢纽 (FULL height Y_BOT..Y_TOP — flush top & bottom with all columns!)
    # ------------------------------------------------------------------
    c3_items = [
        ("嵌套设定", "  5 传统核心 + 10 项高阶指标", 7.04),
        ("联合 Wald 检验显著", "  OLS p = 0.0018 | WLS p = 0.0116", 6.22),
        ("配对 CV 增益微弱", "  10×5 折 RMSE 仅降 0.0130", 5.40),
        ("Holm 多重校正与共线性", "  OLS 无单项显著，WLS 仅 STL%", 4.58),
    ]
    c3_lines = []
    for head, desc, pt in c3_items:
        c3_lines.append(("• " + head, {"weight": "bold", "size": 8.4, "y": pt}))
        c3_lines.append((desc, {"color": C_MUTED, "size": 7.9, "y": pt - 0.31}))
    c3_lines.append(("  合并后最大 VIF 飙升至 285", {"color": C_MUTED, "size": 7.9, "y": 4.58 - 0.59}))

    draw_card(
        ax,
        xs[2],
        Y_BOT,
        col_w,
        Y_TOP - Y_BOT,
        header="Stage 3  高阶增量信息检验",
        header_color=C_ORANGE,
        border_color="#D9A07E",
        lines=c3_lines,
    )
    # Embedded warm highlight decision box inside bottom of Stage 3 card
    dec_pad = 0.14
    dec_y = Y_BOT + 0.16
    dec_h = 0.88
    ax.add_patch(
        FancyBboxPatch(
            (xs[2] + dec_pad, dec_y),
            col_w - 2 * dec_pad,
            dec_h,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor="#FDF3EC",
            edgecolor="#E2B292",
            linewidth=0.95,
            zorder=4,
        )
    )
    ax.text(
        xs[2] + col_w / 2.0,
        dec_y + 0.61,
        "决策结论：不并入高阶指标",
        fontsize=8.5,
        fontweight="bold",
        color=C_ORANGE,
        va="center",
        ha="center",
        zorder=5,
    )
    ax.text(
        xs[2] + col_w / 2.0,
        dec_y + 0.27,
        "Stage 4 统一沿用 5 核心变量",
        fontsize=8.05,
        fontweight="bold",
        color=C_TEXT,
        va="center",
        ha="center",
        zorder=5,
    )

    # ------------------------------------------------------------------
    # Col 4: 分布与非线性拓展 (3 equal cards symmetrically centered at Y_MID = 5.30!)
    # ------------------------------------------------------------------
    h_three = 1.54
    gap_three = (Y_TOP - Y_BOT - 3 * h_three) / 2.0  # (5.10 - 4.62) / 2 = 0.24
    y4_bot = Y_BOT                             # 2.75 .. 4.29 (center 3.52)
    y4_mid = y4_bot + h_three + gap_three      # 4.53 .. 6.07 (center 5.30 = Y_MID!)
    y4_top = y4_mid + h_three + gap_three      # 6.31 .. 7.85 (center 7.08)
    yc4_top = y4_top + h_three / 2.0           # 7.08 (+1.78 from Y_MID)
    yc4_mid = y4_mid + h_three / 2.0           # 5.30 (exact Y_MID!)
    yc4_bot = y4_bot + h_three / 2.0           # 3.52 (-1.78 from Y_MID)

    draw_card(
        ax,
        xs[3],
        y4_top,
        col_w,
        h_three,
        header="Stage 4.1  条件分位数回归",
        header_color=C_TEAL,
        header_h=0.44,
        pad_top=0.13,
        pad_bot=0.13,
        lines=[
            ("• 0.10 / 0.25 / 0.50 / 0.75 / 0.90", {"size": 8.15}),
            ("• MPG 斜率 0.1125 → 0.0663 趋缓", {"size": 8.15}),
            ("• 500 次 Bootstrap：Q25–Q75 含 0", {"size": 8.0}),
        ],
    )

    draw_card(
        ax,
        xs[3],
        y4_mid,
        col_w,
        h_three,
        header="Stage 4.2  GAM 与 GAMLSS",
        header_color=C_TEAL,
        header_h=0.44,
        pad_top=0.13,
        pad_bot=0.13,
        lines=[
            ("• 自然三次样条 (df=4) + 尺度方程", {"size": 8.15}),
            ("• Age 倒 U | MPG 压缩残差波动", {"size": 8.15}),
            ("GAM 0.9431 | GAMLSS MAE 0.6779", {"weight": "bold", "color": C_TEAL, "size": 7.85}),
        ],
    )

    draw_card(
        ax,
        xs[3],
        y4_bot,
        col_w,
        h_three,
        header="Stage 4.3  XGBoost–TreeSHAP",
        header_color=C_TEAL,
        header_h=0.44,
        pad_top=0.13,
        pad_bot=0.13,
        lines=[
            ("• 浅树正则化 (depth=2) 防过拟合", {"size": 8.15}),
            ("• 贡献：MPG 43% > Age 25% > PTS 22%", {"size": 7.55}),
            ("• 最强交互 PTS×MPG 与个案瀑布图", {"size": 8.0}),
        ],
    )

    # ------------------------------------------------------------------
    # Col 5: Stage 4.4 六模型折外对比 (top) ↓ Stage 4.5 四项稳健性检验 (bottom)
    # ------------------------------------------------------------------
    h5_top = 1.54
    gap5 = 0.28
    y5_top = Y_TOP - h5_top          # 6.31 .. 7.85 (exact match with Stage 4.1!)
    yc5_top = y5_top + h5_top / 2.0  # 7.08 (exact match with yc4_top!)
    y5_bot = Y_BOT                   # 2.75 .. 6.03
    h5_bot = y5_top - gap5 - y5_bot  # 3.28

    draw_card(
        ax,
        xs[4],
        y5_top,
        col_w,
        h5_top,
        header="Stage 4.4  六模型折外对比",
        header_color=C_NAVY,
        header_h=0.44,
        pad_top=0.13,
        pad_bot=0.13,
        lines=[
            ("• 10×5 折 CV 统一折外评估", {"size": 8.1}),
            ("• GAM 0.9431 | GAMLSS 0.9444", {"size": 7.9, "weight": "bold", "color": C_TEAL}),
            ("• Score NLL 1.3162（校准最优）", {"size": 7.85, "color": C_TEXT}),
        ],
    )

    s45_pairs = [
        ("(a) 极端薪资截尾（2.5%/97.5%）", "  GAM / GAMLSS 稳居前三，符号不变", 7.45),
        ("(b) 线性与分位加 Age² 对比", "  WLS 误差反升，印证样条必要", 7.55),
        ("(c) 样条自由度 df = 2..5 扫描", "  df = 4 点预测与校准最均衡", 7.55),
        ("(d) XGBoost 树深 1..3 与 SHAP", "  depth = 2 最优，排序 ρ = 1.000", 7.55),
    ]
    s45_lines = []
    # Pair-grouped vertical positions inside y5_bot (2.75) .. y5_bot + h5_bot - 0.44 (5.59)
    pair_tops = [5.38, 4.66, 3.94, 3.22]
    for (p_head, p_desc, d_sz), pt in zip(s45_pairs, pair_tops):
        s45_lines.append((p_head, {"weight": "bold", "size": 8.0, "y": pt}))
        s45_lines.append((p_desc, {"color": C_MUTED, "size": d_sz, "y": pt - 0.27}))

    draw_card(
        ax,
        xs[4],
        y5_bot,
        col_w,
        h5_bot,
        header="Stage 4.5  四项稳健性检验",
        header_color=C_NAVY,
        header_h=0.44,
        lines=s45_lines,
    )

    # Internal Col 5 arrow: Stage 4.4 -> Stage 4.5
    draw_arrow(
        ax,
        (xs[4] + col_w / 2.0, y5_top - 0.04),
        (xs[4] + col_w / 2.0, y5_bot + h5_bot + 0.04),
        C_NAVY,
    )

    # ------------------------------------------------------------------
    # Bottom Row 2 (y = 1.30 .. 2.30): Diagnostics Support (left) + Ch 5 Conclusions (right)
    # ------------------------------------------------------------------
    y_row2 = 1.30
    h_row2 = 1.00

    # Left card spans Col 1..Col 3 (x0 .. x2 + col_w) -> clean 2x2 diagnostic grid
    diag_x = xs[0]
    diag_w = (xs[2] + col_w) - xs[0]  # 10.07"
    diag_body = FancyBboxPatch(
        (diag_x, y_row2),
        diag_w,
        h_row2,
        boxstyle="round,pad=0.0,rounding_size=0.12",
        facecolor=C_STAGE_BG,
        edgecolor="#B8C4CE",
        linewidth=1.1,
        linestyle="-",
        zorder=3,
    )
    ax.add_patch(diag_body)
    # Left accent pill header strip inside horizontal card
    diag_hdr_w = 2.32
    ax.add_patch(
        FancyBboxPatch(
            (diag_x, y_row2),
            diag_hdr_w,
            h_row2,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=C_SLATE,
            edgecolor=C_SLATE,
            linewidth=0.8,
            zorder=4,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (diag_x + diag_hdr_w * 0.55, y_row2),
            diag_hdr_w * 0.45,
            h_row2,
            boxstyle="square,pad=0.0",
            facecolor=C_SLATE,
            edgecolor="none",
            zorder=4,
        )
    )
    ax.text(
        diag_x + diag_hdr_w / 2.0,
        y_row2 + h_row2 / 2.0,
        "全流程模型诊断\n与质量控制",
        fontsize=9.4,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        ha="center",
        linespacing=1.30,
        zorder=5,
    )
    # 2x2 diagnostic items cleanly placed inside right part of the card
    dx_c1 = diag_x + diag_hdr_w + 0.24
    dx_c2 = diag_x + diag_hdr_w + 3.98
    dy_r1 = y_row2 + 0.68
    dy_r2 = y_row2 + 0.30
    ax.text(dx_c1, dy_r1, "• 共线性控制：传统 M1 最大 VIF = 1.55", fontsize=8.3, color=C_TEXT, va="center", ha="left", zorder=5)
    ax.text(dx_c2, dy_r1, "• 异方差修正：BP / Spearman / GQ 三重检验", fontsize=8.3, color=C_TEXT, va="center", ha="left", zorder=5)
    ax.text(dx_c1, dy_r2, "• 稳健推断：FGLS 逆方差加权 + HC3 标准误", fontsize=8.3, color=C_TEXT, va="center", ha="left", zorder=5)
    ax.text(dx_c2, dy_r2, "• 影响点复核：Cook's D 与留一法（符号不变）", fontsize=8.3, color=C_TEXT, va="center", ha="left", zorder=5)

    # Right card spans Col 4..Col 5 (x3 .. x4 + col_w) -> Chapter 5 Conclusions & Applications
    ch5_x = xs[3]
    ch5_w = (xs[4] + col_w) - xs[3]  # 6.505"
    ax.add_patch(
        FancyBboxPatch(
            (ch5_x, y_row2),
            ch5_w,
            h_row2,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=C_CARD_BG,
            edgecolor=C_TEAL,
            linewidth=1.2,
            zorder=3,
        )
    )
    ch5_hdr_w = 1.88
    ax.add_patch(
        FancyBboxPatch(
            (ch5_x, y_row2),
            ch5_hdr_w,
            h_row2,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=C_TEAL,
            edgecolor=C_TEAL,
            linewidth=0.8,
            zorder=4,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (ch5_x + ch5_hdr_w * 0.55, y_row2),
            ch5_hdr_w * 0.45,
            h_row2,
            boxstyle="square,pad=0.0",
            facecolor=C_TEAL,
            edgecolor="none",
            zorder=4,
        )
    )
    ax.text(
        ch5_x + ch5_hdr_w / 2.0,
        y_row2 + h_row2 / 2.0,
        "Stage 5\n结论与应用",
        fontsize=9.6,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
        ha="center",
        linespacing=1.30,
        zorder=5,
    )
    c5x = ch5_x + ch5_hdr_w + 0.22
    ax.text(c5x, y_row2 + 0.76, "• 核心驱动：MPG、Age、avg_PTS 贡献近九成，折外 R² ≈ 0.50", fontsize=8.1, color=C_TEXT, va="center", ha="left", zorder=5)
    ax.text(c5x, y_row2 + 0.49, "• 业务应用：GAMLSS 90% 报价区间风控与 TreeSHAP 性价比排查", fontsize=8.1, color=C_TEXT, va="center", ha="left", zorder=5)
    ax.text(c5x, y_row2 + 0.22, "• 改进方向：拓展多赛季面板数据、制度变量与非高斯分布族", fontsize=8.1, color=C_TEXT, va="center", ha="left", zorder=5)

    # ------------------------------------------------------------------
    # Clean, Direct Horizontal & Vertical Connectors (Zero Clutter!)
    # ------------------------------------------------------------------
    # 1. Stage 1 container (Col 1) -> symmetric split to Stage 2a & Stage 2b (Col 2)
    x1_out = xs[0] + col_w + stage1_pad_x
    gx12 = x1_out + (xs[1] - x1_out) * 0.40
    draw_seg(ax, (x1_out, Y_MID), (gx12, Y_MID), C_BLUE)
    draw_seg(ax, (gx12, yc_two_bot), (gx12, yc_two_top), C_BLUE)
    draw_arrow(ax, (gx12, yc_two_top), (xs[1] - 0.04, yc_two_top), C_BLUE)
    draw_arrow(ax, (gx12, yc_two_bot), (xs[1] - 0.04, yc_two_bot), C_BLUE)

    # 2. Col 2 (2a & 2b) -> TWO straight parallel horizontal arrows into full-height Stage 3!
    draw_arrow(ax, (xs[1] + col_w + 0.04, yc_two_top), (xs[2] - 0.04, yc_two_top), C_ORANGE)
    draw_arrow(ax, (xs[1] + col_w + 0.04, yc_two_bot), (xs[2] - 0.04, yc_two_bot), C_ORANGE)

    # 3. Col 3 (full-height Stage 3) -> THREE straight parallel horizontal arrows into Col 4!
    for yc in (yc4_top, yc4_mid, yc4_bot):
        draw_arrow(ax, (xs[2] + col_w + 0.04, yc), (xs[3] - 0.04, yc), C_TEAL)

    # 4. Col 4 (Stage 4.1–4.3) -> clean vertical collector bus -> Stage 4.4 (top of Col 5)
    gx45 = xs[3] + col_w + gutter * 0.48
    for yc in (yc4_top, yc4_mid, yc4_bot):
        draw_seg(ax, (xs[3] + col_w + 0.04, yc), (gx45, yc), C_NAVY)
    draw_seg(ax, (gx45, yc4_bot), (gx45, yc4_top), C_NAVY)
    draw_arrow(ax, (gx45, yc5_top), (xs[4] - 0.04, yc5_top), C_NAVY)

    # 5. Col 5 (Stage 4.5) -> straight vertical arrow down into Stage 5 Conclusions!
    draw_arrow(
        ax,
        (xs[4] + col_w / 2.0, Y_BOT - 0.04),
        (xs[4] + col_w / 2.0, y_row2 + h_row2 + 0.04),
        C_TEAL,
    )

    # 6. Bottom diagnostics bar -> TWO identical-length crisp dashed upward arrows to Col 2 & Col 3
    for col_idx in (1, 2):
        draw_arrow(
            ax,
            (xs[col_idx] + col_w / 2.0, y_row2 + h_row2 + 0.04),
            (xs[col_idx] + col_w / 2.0, Y_BOT - 0.04),
            C_SLATE,
            lw=1.35,
            ls="--",
            head_length=5.5,
            head_width=3.5,
        )

    # ------------------------------------------------------------------
    # Bottom Row 3: Six-Model Benchmark Strip
    # ------------------------------------------------------------------
    ax.add_patch(
        FancyBboxPatch(
            (0.40, 0.24),
            17.20,
            0.84,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=C_STAGE_BG,
            edgecolor=C_NAVY,
            linewidth=1.15,
            zorder=3,
        )
    )
    ax.text(
        0.68,
        0.84,
        "Stage 4.4  六模型统一 10×5 折样本外交叉验证成绩对比（5 核心变量）",
        fontsize=10.0,
        fontweight="bold",
        color=C_NAVY,
        va="center",
        ha="left",
        zorder=4,
    )
    ax.text(
        0.68,
        0.47,
        "① GAM (RMSE 0.9431, R² 0.5027)   >   ② GAMLSS (0.9444, MAE 0.6779)   >   ③ GAMLSS-Score (0.9460, NLL 1.3162)   >   ④ XGBoost (0.9493)   >   ⑤ FGLS-WLS (0.9563)   >   ⑥ OLS (0.9585)",
        fontsize=9.35,
        color=C_TEXT,
        va="center",
        ha="left",
        zorder=4,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=205, bbox_inches="tight", pad_inches=0.12, facecolor=C_CANVAS)
    plt.close(fig)
    print(f"Saved symmetric flowchart to: {OUT_PATH}")


if __name__ == "__main__":
    main()
