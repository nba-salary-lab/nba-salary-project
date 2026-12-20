"""Generate high-DPI NBA tactical artwork, centered STIX LaTeX equations, and charts."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAMPAS = "#F5F3EE"
OATMEAL = "#ECE8DF"
TERRA_TINT = "#F2E3DA"
CHARCOAL = "#181817"
BODY = "#2E2D2A"
MUTED = "#6B6860"
HAIRLINE = "#D4CEC1"
TERRACOTTA = "#D97757"
DEEP_TERRA = "#BE5835"
NAVY = "#17324D"
TEAL = "#227485"

# Unified font family inside charts: Microsoft YaHei (matching slides 100%)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def draw_half_court(ax, line_color, lw=1.6, alpha=1.0, orientation="vertical"):
    if orientation == "vertical":
        ax.add_patch(Rectangle((-25, 0), 50, 47, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Rectangle((-8, 0), 16, 19, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Rectangle((-6, 0), 12, 19, fill=False, ec=line_color, lw=lw * 0.7, alpha=alpha * 0.6))
        for yt in [7, 8, 11, 14]:
            ax.plot([-8.8, -8], [yt, yt], color=line_color, lw=lw * 0.85, alpha=alpha)
            ax.plot([8, 8.8], [yt, yt], color=line_color, lw=lw * 0.85, alpha=alpha)
        ax.add_patch(Arc((0, 19), 12, 12, angle=0, theta1=0, theta2=180, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 19), 12, 12, angle=0, theta1=180, theta2=360, ec=line_color, lw=lw * 0.85, ls="--", alpha=alpha * 0.75))
        ax.plot([-3, 3], [4, 4], color=line_color, lw=lw * 1.4, alpha=alpha)
        ax.add_patch(Circle((0, 5.25), 0.85, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 5.25), 8, 8, angle=0, theta1=0, theta2=180, ec=line_color, lw=lw * 0.85, alpha=alpha))
        ax.plot([-22, -22], [0, 14], color=line_color, lw=lw, alpha=alpha)
        ax.plot([22, 22], [0, 14], color=line_color, lw=lw, alpha=alpha)
        theta = np.degrees(np.arccos(22.0 / 23.75))
        ax.add_patch(Arc((0, 5.25), 47.5, 47.5, angle=0, theta1=theta, theta2=180 - theta, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 47), 12, 12, angle=0, theta1=180, theta2=360, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 47), 4, 4, angle=0, theta1=180, theta2=360, ec=line_color, lw=lw * 0.8, alpha=alpha * 0.8))
    else:
        ax.add_patch(Rectangle((0, -25), 47, 50, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Rectangle((28, -8), 19, 16, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Rectangle((28, -6), 19, 12, fill=False, ec=line_color, lw=lw * 0.65, alpha=alpha * 0.55))
        for xt in [33, 36, 39, 40]:
            ax.plot([xt, xt], [-8.8, -8], color=line_color, lw=lw * 0.8, alpha=alpha)
            ax.plot([xt, xt], [8, 8.8], color=line_color, lw=lw * 0.8, alpha=alpha)
        ax.add_patch(Arc((28, 0), 12, 12, angle=0, theta1=90, theta2=270, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((28, 0), 12, 12, angle=0, theta1=-90, theta2=90, ec=line_color, lw=lw * 0.8, ls="--", alpha=alpha * 0.7))
        ax.plot([43, 43], [-3, 3], color=line_color, lw=lw * 1.4, alpha=alpha)
        ax.add_patch(Circle((41.75, 0), 0.85, fill=False, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((41.75, 0), 8, 8, angle=0, theta1=90, theta2=270, ec=line_color, lw=lw * 0.8, alpha=alpha))
        ax.plot([33, 47], [-22, -22], color=line_color, lw=lw, alpha=alpha)
        ax.plot([33, 47], [22, 22], color=line_color, lw=lw, alpha=alpha)
        theta = np.degrees(np.arccos(22.0 / 23.75))
        ax.add_patch(Arc((41.75, 0), 47.5, 47.5, angle=0, theta1=90 + theta, theta2=270 - theta, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 0), 12, 12, angle=0, theta1=-90, theta2=90, ec=line_color, lw=lw, alpha=alpha))
        ax.add_patch(Arc((0, 0), 4, 4, angle=0, theta1=-90, theta2=90, ec=line_color, lw=lw * 0.8, alpha=alpha * 0.8))


def draw_basketball_icon(ax, cx, cy, r, stroke_color, fill_color=None, lw=1.4, alpha=1.0):
    if fill_color:
        ax.add_patch(Circle((cx, cy), r, fc=fill_color, ec=stroke_color, lw=lw, alpha=alpha, zorder=5))
    else:
        ax.add_patch(Circle((cx, cy), r, fill=False, ec=stroke_color, lw=lw, alpha=alpha, zorder=5))
    ax.plot([cx - r, cx + r], [cy, cy], color=stroke_color, lw=lw * 0.85, alpha=alpha, zorder=6)
    ax.plot([cx, cx], [cy - r, cy + r], color=stroke_color, lw=lw * 0.85, alpha=alpha, zorder=6)
    t = np.linspace(-0.78, 0.78, 60)
    ax.plot(cx - r * 0.56 + r * 0.24 * np.cos(t * 2), cy + r * 0.86 * np.sin(t), color=stroke_color, lw=lw * 0.8, alpha=alpha, zorder=6)
    ax.plot(cx + r * 0.56 - r * 0.24 * np.cos(t * 2), cy + r * 0.86 * np.sin(t), color=stroke_color, lw=lw * 0.8, alpha=alpha, zorder=6)


def make_cover_court():
    fig, ax = plt.subplots(figsize=(5.33, 7.5), dpi=300)
    fig.patch.set_facecolor(TERRACOTTA)
    ax.set_facecolor(TERRACOTTA)
    draw_half_court(ax, CHARCOAL, lw=1.45, alpha=0.88, orientation="vertical")

    ax.add_patch(Circle((-12.5, 31.5), 2.1, fc=PAMPAS, ec=CHARCOAL, lw=1.6, zorder=10))
    ax.text(-12.5, 31.5, "PG", ha="center", va="center", fontsize=8.5, fontweight="bold", color=CHARCOAL, zorder=11)
    ax.add_patch(Circle((-2.5, 25.0), 2.1, fc=CHARCOAL, ec=CHARCOAL, lw=1.6, zorder=10))
    ax.text(-2.5, 25.0, "C", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAMPAS, zorder=11)
    ax.plot([-5.8, -3.4], [26.8, 28.8], color=CHARCOAL, lw=2.2, zorder=9)

    ax.add_patch(FancyArrowPatch((-10.5, 30.2), (6.5, 13.5), connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>,head_length=6,head_width=3.5", linestyle=(0, (4, 3)), lw=1.65, color=CHARCOAL, zorder=8))
    ax.add_patch(FancyArrowPatch((-1.2, 22.8), (-1.8, 10.2), connectionstyle="arc3,rad=0.14",
                                 arrowstyle="-|>,head_length=5.5,head_width=3.2", lw=1.4, color=CHARCOAL, alpha=0.85, zorder=8))
    ax.add_patch(FancyArrowPatch((8.2, 13.2), (21.6, 8.2), connectionstyle="arc3,rad=0.18",
                                 arrowstyle="-|>,head_length=5.5,head_width=3.2", lw=1.5, color=PAMPAS, zorder=9))

    ax.plot([22.7, 24.3], [6.4, 8.0], color=CHARCOAL, lw=1.9, zorder=10)
    ax.plot([24.3, 22.7], [6.4, 8.0], color=CHARCOAL, lw=1.9, zorder=10)
    ax.text(23.5, 3.6, "3PT", ha="center", va="center", fontsize=6.8, color=CHARCOAL, fontweight="bold")

    draw_basketball_icon(ax, 0, 41.0, 2.8, CHARCOAL, fill_color=TERRACOTTA, lw=1.35, alpha=0.92)

    ax.text(-24.2, -2.5, "NBA 2025-26  ·  SALARY REGRESSION", fontsize=7.8, color=CHARCOAL, alpha=0.9)
    ax.text(24.2, -2.5, "N = 431", ha="right", fontsize=7.8, color=CHARCOAL, fontweight="bold", alpha=0.9)
    ax.text(-24.2, 49.8, "HALF-COURT SCHEMATIC", fontsize=7.4, color=CHARCOAL, alpha=0.78)

    ax.set_xlim(-28.5, 28.5)
    ax.set_ylim(53, -6)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT_DIR / "cover_court.png", dpi=300, facecolor=TERRACOTTA)
    plt.close(fig)


def make_section_court(filename, variant="q2"):
    fig, ax = plt.subplots(figsize=(6.4, 7.5), dpi=300)
    fig.patch.set_facecolor(CHARCOAL)
    ax.set_facecolor(CHARCOAL)
    draw_half_court(ax, "#D6D1C5", lw=1.25, alpha=0.26, orientation="horizontal")

    if variant == "q1_intro":
        # Clean minimalist architectural half-court with subtle center circle terracotta ring
        ax.add_patch(Arc((0, 0), 12, 12, angle=0, theta1=-90, theta2=90, ec=TERRACOTTA, lw=1.8, alpha=0.85, zorder=9))
        ax.add_patch(Circle((41.75, 0), 1.0, fc=TERRACOTTA, ec=TERRACOTTA, lw=1.2, alpha=0.9, zorder=10))
        ax.plot([28, 28], [-8, 8], color=TERRACOTTA, lw=1.3, alpha=0.55, zorder=8)
    elif variant == "q1_desc":
        # Subtle data-scouting scatter points along the 3pt arc & paint
        pts = [(36, -3), (38, 2), (34, 4), (31, -5), (21, -13), (18, -6), (17, 1), (19, 9), (24, 15), (37, 20), (38, -20), (27, -17)]
        for px, py in pts:
            ax.add_patch(Circle((px, py), 1.05, fc=TERRACOTTA, ec="none", alpha=0.72, zorder=9))
        for px, py in [(37, 0), (17.5, 0), (35, -19)]:
            ax.add_patch(Circle((px, py), 2.1, fc="none", ec="#E8E4D9", lw=1.1, alpha=0.65, zorder=10))
    elif variant == "q2":
        ax.add_patch(Circle((14, -10), 2.0, fc=CHARCOAL, ec=TERRACOTTA, lw=1.8, zorder=10))
        ax.text(14, -10, "X", ha="center", va="center", fontsize=9, color=TERRACOTTA, fontweight="bold", zorder=11)
        ax.add_patch(Circle((24, -2), 1.9, fc=TERRACOTTA, ec=TERRACOTTA, lw=1.5, zorder=10))
        ax.text(24, -2, "W", ha="center", va="center", fontsize=8.5, color=CHARCOAL, fontweight="bold", zorder=11)
        ax.add_patch(FancyArrowPatch((16.2, -9.2), (35.5, 3.0), connectionstyle="arc3,rad=-0.22",
                                     arrowstyle="-|>,head_length=6,head_width=3.5", linestyle=(0, (4, 3)), lw=1.6, color=TERRACOTTA, zorder=9))
        ax.add_patch(FancyArrowPatch((25.2, -0.2), (20.5, 13.5), connectionstyle="arc3,rad=0.18",
                                     arrowstyle="-|>,head_length=5.5,head_width=3.2", lw=1.4, color="#E8E4D9", alpha=0.75, zorder=9))
        ax.text(20.5, 16.5, "FGLS-WLS", ha="center", fontsize=8.5, color="#E8E4D9", alpha=0.88)
    elif variant == "q3":
        xs = np.linspace(8, 38, 80)
        ys = -14 + 26 * np.sin((xs - 8) / 30 * np.pi * 0.85)
        ax.plot(xs, ys, color=TERRACOTTA, lw=2.0, alpha=0.9, zorder=9)
        ax.fill_between(xs, ys - 3.2, ys + 3.2, color=TERRACOTTA, alpha=0.14, zorder=8)
        for px, py in [(14, -2.5), (25, 11.4), (35, 3.8)]:
            ax.add_patch(Circle((px, py), 1.1, fc=CHARCOAL, ec=TERRACOTTA, lw=1.6, zorder=10))
        ax.text(25, 15.8, "GAM / GAMLSS SPLINE", ha="center", fontsize=8.5, color=TERRACOTTA, alpha=0.92)
    else:
        draw_basketball_icon(ax, 25, 0, 7.5, TERRACOTTA, fill_color=CHARCOAL, lw=1.6, alpha=0.9)
        ax.add_patch(Arc((25, 0), 21, 21, angle=0, theta1=30, theta2=210, ec="#D6D1C5", lw=1.1, ls="--", alpha=0.45))

    ax.set_xlim(-3, 50)
    ax.set_ylim(-29, 29)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT_DIR / filename, dpi=300, facecolor=CHARCOAL)
    plt.close(fig)


def make_m1_elasticity_chart():
    vars_lbl = ["avg_PTS (+0.10)", "avg_TRB (+0.10)", "MPG (+1 分钟)", "Age (+1 岁)", "eFG% (+0.10)"]
    vals = [27.8, 19.3, 8.4, 8.1, -18.8]
    colors = [NAVY, TEAL, TEAL, TEAL, DEEP_TERRA]

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=300)
    fig.patch.set_facecolor(PAMPAS)
    ax.set_facecolor(PAMPAS)

    y = np.arange(len(vars_lbl))[::-1]
    ax.barh(y, vals, height=0.52, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0, color=CHARCOAL, lw=1.1, zorder=4)

    for yi, v in zip(y, vals):
        offset = 1.2 if v >= 0 else -1.2
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, yi, f"{v:+.1f}%", va="center", ha=ha, fontsize=11.0,
                fontweight="bold", color=DEEP_TERRA if v < 0 else CHARCOAL)

    ax.set_yticks(y)
    ax.set_yticklabels(vars_lbl, fontsize=10.8, color=CHARCOAL)
    ax.set_xlim(-30, 39)
    ax.set_xlabel("控制其余变量不变时，单单位变动对应薪资变化百分比", fontsize=9.8, color=BODY, labelpad=8)
    ax.grid(axis="x", color=HAIRLINE, ls=":", lw=0.8, zorder=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9.5)

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "slide11_m1_elasticity.png", dpi=300, facecolor=PAMPAS)
    plt.close(fig)


def make_2b_elasticity_chart():
    vars_lbl = ["DWS (+1 胜场)", "USG% (+1%)", "Age (+1 岁)", "STL% (+1%)"]
    vals = [51.6, 11.0, 9.3, -18.7]
    colors = [NAVY, TEAL, TEAL, DEEP_TERRA]

    fig, ax = plt.subplots(figsize=(5.8, 3.2), dpi=300)
    fig.patch.set_facecolor(PAMPAS)
    ax.set_facecolor(PAMPAS)

    y = np.arange(len(vars_lbl))[::-1]
    ax.barh(y, vals, height=0.50, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0, color=CHARCOAL, lw=1.1, zorder=4)

    for yi, v in zip(y, vals):
        offset = 1.8 if v >= 0 else -1.8
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, yi, f"{v:+.1f}%", va="center", ha=ha, fontsize=10.8,
                fontweight="bold", color=DEEP_TERRA if v < 0 else CHARCOAL)

    ax.set_yticks(y)
    ax.set_yticklabels(vars_lbl, fontsize=10.5, color=CHARCOAL)
    ax.set_xlim(-32, 68)
    ax.set_xlabel("高阶路径 M1 单单位变动对应薪资变化百分比", fontsize=9.5, color=BODY, labelpad=7)
    ax.grid(axis="x", color=HAIRLINE, ls=":", lw=0.8, zorder=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(HAIRLINE)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9.2)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "slide13_2b_elasticity.png", dpi=300, facecolor=PAMPAS)
    plt.close(fig)


def make_mini_ball_badge():
    fig, ax = plt.subplots(figsize=(0.6, 0.6), dpi=300)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    draw_basketball_icon(ax, 0, 0, 0.88, DEEP_TERRA, fill_color=None, lw=1.8, alpha=1.0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT_DIR / "mini_ball.png", dpi=300, transparent=True)
    plt.close(fig)


def make_formula_png(filename, tex, bg_hex, fontsize=15, figsize=(6.0, 0.72), color=CHARCOAL):
    """Render centered, tight-cropped 400-DPI STIX LaTeX equation PNG matched to panel background."""
    fig, ax = plt.subplots(figsize=figsize, dpi=400)
    fig.patch.set_facecolor(bg_hex)
    ax.set_facecolor(bg_hex)
    ax.text(0.5, 0.5, tex, ha="center", va="center", fontsize=fontsize,
            color=color, math_fontfamily="stix", transform=ax.transAxes)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT_DIR / filename, dpi=400, facecolor=bg_hex, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_all_formulas():
    # Hero Centered Fitted / Core Equations
    make_formula_png(
        "eq_p3_logsal.png",
        r"$\mathrm{logSalary} = \ln\!\left(\dfrac{\mathrm{Salary}_{2025\text{-}26}}{10{,}000}\right)$",
        bg_hex=OATMEAL, fontsize=18.0, figsize=(6.5, 0.85)
    )
    make_formula_png(
        "eq_fit_2a.png",
        r"$\widehat{\mathrm{logSalary}} = 2.2717 + 0.0778\,\mathrm{Age} - 2.0835\,\mathrm{eFG\%} + 2.4562\,\mathrm{avg\_PTS} + 1.7634\,\mathrm{avg\_TRB} + 0.0805\,\mathrm{MPG}$",
        bg_hex=OATMEAL, fontsize=14.8, figsize=(11.2, 0.65)
    )
    make_formula_png(
        "eq_fit_2b.png",
        r"$\widehat{\mathrm{logSalary}} = 1.8757 + 0.4159\,\mathrm{DWS} - 0.2071\,\mathrm{STL\%} + 0.1046\,\mathrm{USG\%} + 0.0890\,\mathrm{Age}$",
        bg_hex=OATMEAL, fontsize=15.5, figsize=(10.2, 0.65)
    )
    make_formula_png(
        "eq_fit_gamlss.png",
        r"$\ln \hat{\sigma}_i = -0.1474 - 0.1251\,\widetilde{\mathrm{Age}}_i - 0.2043\,\widetilde{\mathrm{MPG}}_i$",
        bg_hex=OATMEAL, fontsize=15.5, figsize=(5.4, 0.68)
    )
    make_formula_png(
        "eq_fit_gamlss_score.png",
        r"$\ln \hat{\sigma}_i = -0.1715 - 0.3387\,\tilde{s}_i$",
        bg_hex=OATMEAL, fontsize=15.5, figsize=(5.4, 0.64)
    )
    make_formula_png(
        "eq_p12_fgls_stacked.png",
        r"$\ln(e_i^2) = \alpha_0 + \alpha_1 \hat{y}_i + u_i$" + "\n" + r"$\hat{\sigma}_i^2 = \exp(\hat{\alpha}_0 + \hat{\alpha}_1 \hat{y}_i),\quad w_i = \dfrac{1}{\hat{\sigma}_i^2}$",
        bg_hex=OATMEAL, fontsize=14.2, figsize=(5.8, 1.18)
    )
    make_formula_png(
        "eq_p11_fgls_both.png",
        r"$\ln(e_i^2) = \alpha_0 + \alpha_1 \hat{y}_i + u_i \quad \Longrightarrow \quad \hat{\sigma}_i^2 = \exp(\hat{\alpha}_0 + \hat{\alpha}_1 \hat{y}_i),\quad w_i = \dfrac{1}{\hat{\sigma}_i^2}$",
        bg_hex=OATMEAL, fontsize=15.0, figsize=(10.6, 0.72)
    )

    # Theory Slide 1 (P9): OLS, WLS, HC3
    make_formula_png(
        "eq_th_ols.png",
        r"$y = X\beta + \varepsilon,\quad \mathrm{Var}(\varepsilon \mid X) = \mathrm{diag}(\sigma_1^2,\dots,\sigma_n^2)$",
        bg_hex=OATMEAL, fontsize=14.5, figsize=(6.2, 0.60)
    )
    make_formula_png(
        "eq_th_wls.png",
        r"$\hat{\beta}_{\mathrm{WLS}} = (X^\top W X)^{-1} X^\top W y,\quad W = \mathrm{diag}(w_1,\dots,w_n)$",
        bg_hex=OATMEAL, fontsize=14.5, figsize=(6.2, 0.60)
    )
    make_formula_png(
        "eq_th_hc3.png",
        r"$\widehat{\mathrm{Var}}_{\mathrm{HC3}}(\hat{\beta}) = (X^\top W X)^{-1}\!\left(\sum_{i=1}^n \dfrac{w_i^2 e_i^2}{(1-h_{ii})^2}\,x_i x_i^\top\right)\!(X^\top W X)^{-1}$",
        bg_hex=OATMEAL, fontsize=13.5, figsize=(6.6, 0.82)
    )

    # Theory Slide 2 (P10): VIF, BIC/Lasso, Cook's D, Wald
    make_formula_png(
        "eq_th_vif.png",
        r"$\mathrm{VIF}_j = \dfrac{1}{1 - R_j^2}$",
        bg_hex=OATMEAL, fontsize=16.0, figsize=(3.2, 0.72)
    )
    make_formula_png(
        "eq_th_bic.png",
        r"$\mathrm{BIC} = -2\ell(\hat{\theta}) + p\ln n$",
        bg_hex=OATMEAL, fontsize=15.0, figsize=(4.5, 0.72)
    )
    make_formula_png(
        "eq_th_cook.png",
        r"$D_i = \dfrac{e_i^2}{p\,\hat{\sigma}^2}\cdot\dfrac{h_{ii}}{(1-h_{ii})^2}$",
        bg_hex=OATMEAL, fontsize=15.0, figsize=(3.8, 0.74)
    )
    make_formula_png(
        "eq_th_wald.png",
        r"$W = (R\hat{\beta})^\top \left(R\,\widehat{\mathrm{Var}}_{\mathrm{HC3}}\,R^\top\right)^{-1}\!(R\hat{\beta}) \sim \chi^2_q$",
        bg_hex=OATMEAL, fontsize=13.8, figsize=(5.6, 0.68)
    )

    # Theory Slide 3 (P20): QR, GAM, GAMLSS
    make_formula_png(
        "eq_th_qr.png",
        r"$\hat{\beta}(\tau) = \arg\min_\beta \sum_{i=1}^n \rho_\tau(y_i - x_i^\top \beta)$",
        bg_hex=OATMEAL, fontsize=14.5, figsize=(5.4, 0.68)
    )
    make_formula_png(
        "eq_th_gam.png",
        r"$\mu_i = \beta_0 + \sum_{k} f_k(x_{ik}) + z_i^\top \theta$",
        bg_hex=OATMEAL, fontsize=15.0, figsize=(5.0, 0.68)
    )
    make_formula_png(
        "eq_th_gamlss.png",
        r"$y_i \mid x_i \sim \mathcal{N}\!\left(\mu_i(x_i),\,\sigma_i^2(x_i)\right),\quad \ln\sigma_i = \gamma_0 + \gamma^\top \tilde{x}_i$",
        bg_hex=OATMEAL, fontsize=13.5, figsize=(6.2, 0.64)
    )

    # Theory Slide 4 (P24): XGBoost & TreeSHAP
    make_formula_png(
        "eq_th_xgb.png",
        r"$\mathcal{L} = \sum_{i=1}^n l(y_i,\hat{y}_i) + \sum_{m=1}^M \left(\gamma T_m + \dfrac{1}{2}\lambda\|w_m\|^2\right)$",
        bg_hex=OATMEAL, fontsize=14.0, figsize=(5.8, 0.76)
    )
    make_formula_png(
        "eq_th_shap.png",
        r"$\hat{y}_i = \phi_0 + \sum_{j=1}^p \phi_{ij}$",
        bg_hex=OATMEAL, fontsize=16.5, figsize=(4.0, 0.72)
    )


if __name__ == "__main__":
    make_cover_court()
    make_section_court("section_q1_intro.png", "q1_intro")
    make_section_court("section_q1_desc.png", "q1_desc")
    make_section_court("section_q2_court.png", "q2")
    make_section_court("section_q3_court.png", "q3")
    make_section_court("section_q4_court.png", "q4")
    make_m1_elasticity_chart()
    make_2b_elasticity_chart()
    make_mini_ball_badge()
    make_all_formulas()
    print("Regenerated all centered formulas and unified-font charts.")
