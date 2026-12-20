"""Build the 36-slide 2025-26 NBA Salary Regression Presentation (.pptx).

Layout & design specifications:
  1. Top 5-section academic breadcrumb navigation bar (current section highlighted
     in terracotta with a matching tab indicator; inactive sections muted warm stone).
  2. Uniform hairline divider under slide titles and subtitles.
  3. Balanced 62:38 editorial asymmetric layouts (left chart + right frameless margin notes)
     for single charts, and clean frameless notes under full-width panoramic charts.
  4. Balanced 2-column layouts for Stage 3 incremental tests and GAMLSS scale equations.
  5. Unified Chinese/English typography (Microsoft YaHei body/tables, STZhongsong headings).
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SLIDES_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SLIDES_DIR.parent
ROOT_DIR = PROJECT_DIR.parent
DESC_DIR = ROOT_DIR / "描述性统计图片"
FIG_DIR = PROJECT_DIR / "outputs" / "figures"
ASSET_DIR = SLIDES_DIR / "assets"
OUT_PPTX = SLIDES_DIR / "NBA球员薪资回归分析_2025-26.pptx"

# ---------------------------------------------------------------------------
# Palette (Warm Parchment x Restrained NBA Terracotta & Navy)
# ---------------------------------------------------------------------------
C_PAMPAS = RGBColor(0xF5, 0xF3, 0xEE)
C_OATMEAL = RGBColor(0xEC, 0xE8, 0xDF)
C_TERRA_TINT = RGBColor(0xF2, 0xE3, 0xDA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_CHARCOAL = RGBColor(0x18, 0x18, 0x17)
C_BODY = RGBColor(0x2B, 0x2A, 0x27)
C_SUB = RGBColor(0x47, 0x45, 0x40)
C_MUTED = RGBColor(0x6D, 0x6A, 0x62)
C_NAV_INACTIVE = RGBColor(0x8C, 0x88, 0x7E)
C_HAIRLINE = RGBColor(0xD4, 0xCE, 0xC1)
C_DARK_RULE = RGBColor(0x42, 0x40, 0x3C)
C_TERRA = RGBColor(0xD9, 0x77, 0x57)
C_TERRA_DEEP = RGBColor(0xBE, 0x58, 0x35)
C_NAVY = RGBColor(0x17, 0x32, 0x4D)
C_TEAL = RGBColor(0x22, 0x74, 0x85)
C_CREAM_TEXT = RGBColor(0xF7, 0xF4, 0xEC)
C_DARK_MUTED = RGBColor(0xD0, 0xCC, 0xC3)

FONT_DISP_LAT = "Cambria"
FONT_DISP_EA = "华文中宋"
FONT_UI = "微软雅黑"

SLIDE_W = 13.333
SLIDE_H = 7.500
ML = 0.62
MR = 12.713
CW = MR - ML    # 12.093"
TOTAL_SLIDES = 36

NAV_SECTIONS = [
    ("01 背景与描述统计", 1.92),
    ("02 双路径线性回归", 1.92),
    ("03 高阶增量检验", 1.72),
    ("04 拓展建模与稳健性", 2.12),
    ("05 结论与应用", 1.62),
]

DIVIDER_NAV_SECTIONS = [
    ("01 背景与描述", 1.20),
    ("02 线性回归", 1.08),
    ("03 增量检验", 1.08),
    ("04 拓展稳健", 1.08),
    ("05 结论应用", 1.04),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def set_run_font(run, latin, ea, size_pt, color, bold=False):
    run.font.name = latin
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        for old in rPr.findall(f"{{{rPr.nsmap['a']}}}{tag.split(':')[1]}"):
            rPr.remove(old)
    for tag, face in (("a:latin", latin), ("a:ea", ea), ("a:cs", latin)):
        el = OxmlElement(tag)
        el.set("typeface", face)
        rPr.append(el)


def set_slide_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_color=None, line_color=None, line_pt=0.75):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_color is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_line(slide, x1, y1, x2, y2, color=C_HAIRLINE, pt=0.75):
    if abs(y1 - y2) < 1e-4:
        return add_rect(slide, min(x1, x2), y1, abs(x2 - x1), max(pt / 72.0, 0.011), fill_color=color)
    return add_rect(slide, x1, min(y1, y2), max(pt / 72.0, 0.011), abs(y2 - y1), fill_color=color)


def add_text(slide, x, y, w, h, text="", disp=False, size=13.0, color=C_CHARCOAL,
             bold=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.32, space_after=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    lat = FONT_DISP_LAT if disp else FONT_UI
    ea = FONT_DISP_EA if disp else FONT_UI
    if text:
        for idx, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            if space_after:
                p.space_after = Pt(space_after)
            r = p.add_run()
            r.text = line
            set_run_font(r, lat, ea, size, color, bold=bold)
    return tb


def add_bullets(slide, x, y, w, h, items, size=13.0, line_spacing=1.38, space_after=12.0,
                bullet_color=C_TERRA_DEEP, text_color=C_BODY, bullet_char="▪ "):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if bullet_char:
            r0 = p.add_run()
            r0.text = bullet_char
            set_run_font(r0, FONT_UI, FONT_UI, size - 1.2, bullet_color, bold=True)
        if isinstance(item, str):
            r = p.add_run()
            r.text = item
            set_run_font(r, FONT_UI, FONT_UI, size, text_color, bold=False)
        else:
            for seg_txt, is_b in item:
                r = p.add_run()
                r.text = seg_txt
                set_run_font(r, FONT_UI, FONT_UI, size, C_CHARCOAL if is_b else text_color, bold=is_b)
    return tb


def add_margin_notes(slide, x, y, w, notes, title_size=13.5, body_size=12.2, gap=0.24):
    """Calm frameless editorial margin notes with equal visual weight across all items."""
    cur_y = y
    for idx, (head, body, _accent) in enumerate(notes):
        add_line(slide, x, cur_y, x + w, cur_y, color=C_HAIRLINE, pt=0.85)
        add_text(slide, x, cur_y + 0.10, w, 0.30, head, size=title_size, color=C_CHARCOAL, bold=True, line_spacing=1.15)
        n_lines = max(2, int((len(body) * (body_size / 12.0)) / (w * 5.2)) + 1)
        bh = 0.26 * n_lines + 0.12
        add_text(slide, x, cur_y + 0.42, w, bh, body, size=body_size, color=C_BODY, line_spacing=1.34)
        cur_y += 0.42 + bh + gap


def add_picture_exact(slide, img_path, x, y, max_w, max_h, frame=True, pad=0.06, align_h="center"):
    """Fit image strictly preserving aspect ratio with tight hairline border."""
    img_path = Path(img_path)
    avail_h = max_h - 2 * pad
    avail_w = max_w - 2 * pad
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(avail_w / iw, avail_h / ih)
    pw, ph = iw * scale, ih * scale
    fw, fh = pw + 2 * pad, ph + 2 * pad
    if align_h == "left":
        fx = x
    elif align_h == "right":
        fx = x + (max_w - fw)
    else:
        fx = x + (max_w - fw) / 2.0
    fy = y + (max_h - fh) / 2.0
    if frame:
        add_rect(slide, fx, fy, fw, fh, fill_color=C_WHITE, line_color=C_HAIRLINE, line_pt=0.65)
    slide.shapes.add_picture(str(img_path), Inches(fx + pad), Inches(fy + pad), width=Inches(pw), height=Inches(ph))
    return fx, fy, fw, fh


def add_formula_centered(slide, eq_filename, x, y, w, h):
    p = ASSET_DIR / eq_filename
    with Image.open(p) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2.0
    py = y + (h - ph) / 2.0
    slide.shapes.add_picture(str(p), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))


def add_hero_formula(slide, y, h, label, eq_filename, accent=C_TERRA_DEEP):
    add_rect(slide, ML, y, CW, h, fill_color=C_OATMEAL)
    add_line(slide, ML, y, MR, y, color=accent, pt=2.0)
    add_text(slide, ML, y + 0.10, CW, 0.28, label, size=11.0, color=accent, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(slide, eq_filename, ML + 0.35, y + 0.38, CW - 0.70, h - 0.48)


def add_clean_footer_note(slide, y, text, h=0.72):
    """Frameless clean editorial takeaway strip (no heavy gray rectangle!)."""
    add_line(slide, ML, y, MR, y, color=C_HAIRLINE, pt=0.8)
    add_text(slide, ML + 0.10, y + 0.08, CW - 0.20, h - 0.08, text,
             size=12.0, color=C_BODY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.35)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    ns = tcPr.nsmap["a"]
    for side, spec in (("lnL", left), ("lnR", right), ("lnT", top), ("lnB", bottom)):
        for old in tcPr.findall(f"{{{ns}}}{side}"):
            tcPr.remove(old)
        ln = OxmlElement(f"a:{side}")
        if spec is None:
            ln.append(OxmlElement("a:noFill"))
        else:
            width_pt, hex_col = spec
            ln.set("w", str(int(width_pt * 12700)))
            ln.set("cap", "flat")
            ln.set("cmpd", "sng")
            solid = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", hex_col)
            solid.append(srgb)
            ln.append(solid)
        tcPr.append(ln)


def add_academic_table(slide, x, y, w, h, headers, rows, col_widths=None, aligns=None,
                       highlight_rows=None, font_size=11.4, header_size=11.4):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    highlight_rows = set(highlight_rows or [])
    if aligns is None:
        aligns = [PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * (n_cols - 1)

    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_PAMPAS
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_borders(cell, top=(1.6, "181817"), bottom=(0.9, "181817"))
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[j]
        p.line_spacing = 1.08
        r = p.add_run()
        r.text = str(htxt)
        set_run_font(r, FONT_UI, FONT_UI, header_size, C_CHARCOAL, bold=True)

    for i, row in enumerate(rows):
        is_hl = i in highlight_rows
        is_last = i == len(rows) - 1
        bg = C_TERRA_TINT if is_hl else (C_PAMPAS if i % 2 == 0 else RGBColor(0xEF, 0xEC, 0xE4))
        bot_spec = (1.6, "181817") if is_last else (0.5, "DAD4C7")
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_borders(cell, top=None, bottom=bot_spec)
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[j]
            p.line_spacing = 1.10
            r = p.add_run()
            r.text = str(val)
            col = C_TERRA_DEEP if (is_hl and (j == 0 or j == n_cols - 1)) else (C_CHARCOAL if is_hl or j == 0 else C_BODY)
            set_run_font(r, FONT_UI, FONT_UI, font_size, col, bold=is_hl)
    return shape


def add_chrome(slide, slide_num, active_idx, title_text, subtitle_text=None):
    """Apply subtle top 5-section breadcrumb navigation bar + clean uniform title divider."""
    set_slide_bg(slide, C_PAMPAS)

    # Top Section Navigation Bar (y=0.00 to 0.42", flush subtle oatmeal strip)
    nav_h = 0.42
    add_rect(slide, 0.0, 0.0, SLIDE_W, nav_h, fill_color=C_OATMEAL)
    add_line(slide, 0.0, nav_h, SLIDE_W, nav_h, color=C_HAIRLINE, pt=0.65)

    # Tiny minimalist basketball emblem on far left of top bar
    ball_path = ASSET_DIR / "mini_ball.png"
    if ball_path.exists():
        slide.shapes.add_picture(str(ball_path), Inches(ML), Inches(0.115), width=Inches(0.19), height=Inches(0.19))

    # 5 Section Navigation Tabs (active section highlighted in terracotta + exact bottom indicator)
    cur_x = ML + 0.32
    for idx, (sec_label, tab_w) in enumerate(NAV_SECTIONS):
        is_act = (idx == active_idx)
        add_text(slide, cur_x, 0.07, tab_w, 0.28, sec_label,
                 size=9.8, color=C_TERRA_DEEP if is_act else C_NAV_INACTIVE,
                 bold=is_act, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
        if is_act:
            # Indicator bar strictly aligned under the active navigation tab!
            add_line(slide, cur_x + 0.14, nav_h - 0.022, cur_x + tab_w - 0.14, nav_h - 0.022, color=C_TERRA_DEEP, pt=2.2)
        if idx < len(NAV_SECTIONS) - 1:
            add_text(slide, cur_x + tab_w, 0.07, 0.15, 0.28, "·", size=10.5, color=C_HAIRLINE,
                     align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
        cur_x += tab_w + 0.15

    # Slide counter on right of top bar
    add_text(slide, MR - 1.10, 0.07, 1.10, 0.28, f"{slide_num:02d} / {TOTAL_SLIDES}",
             size=9.5, color=C_MUTED, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

    # Clean Display Title (no partial orange underline anywhere!)
    add_text(slide, ML, 0.56, CW, 0.48, title_text, disp=True, size=24.0, color=C_CHARCOAL, line_spacing=1.08)

    rule_y = 1.12
    if subtitle_text:
        add_text(slide, ML, 1.07, CW, 0.28, subtitle_text, size=12.0, color=C_SUB, line_spacing=1.12)
        rule_y = 1.38

    # Single uniform full-width hairline (NO partial orange bar that looks like an underline!)
    add_line(slide, ML, rule_y, MR, rule_y, color=C_HAIRLINE, pt=0.75)

    # Quiet minimal footer
    foot_y = 7.08
    add_line(slide, ML, foot_y, MR, foot_y, color=C_HAIRLINE, pt=0.6)
    add_text(slide, ML, foot_y + 0.05, 8.0, 0.24,
             "2025–26 赛季 NBA 球员薪资回归分析  ·  回归分析期末大作业", size=9.0, color=C_MUTED)
    add_text(slide, MR - 2.6, foot_y + 0.05, 2.6, 0.24,
             NAV_SECTIONS[active_idx][0], size=9.0, color=C_MUTED, align=PP_ALIGN.RIGHT)
    return rule_y + 0.18


def build_section_divider(prs, slide_num, active_idx, num_str, tag_str, cn_title, subtitle, items, court_img):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_CHARCOAL)
    if (ASSET_DIR / court_img).exists():
        slide.shapes.add_picture(str(ASSET_DIR / court_img), Inches(6.93), Inches(0.0), width=Inches(6.4), height=Inches(7.5))

    # Top subtle dark navigation breadcrumb strictly contained within left panel (x = 0.78..6.50)
    cur_x = 0.78
    for idx, (sec_label, tab_w) in enumerate(DIVIDER_NAV_SECTIONS):
        is_act = (idx == active_idx)
        add_text(slide, cur_x, 0.22, tab_w, 0.26, sec_label,
                 size=8.5, color=C_TERRA if is_act else RGBColor(0x6E, 0x6B, 0x65),
                 bold=is_act, align=PP_ALIGN.LEFT, line_spacing=1.0)
        cur_x += tab_w + 0.06
    add_line(slide, 0.78, 0.56, 6.50, 0.56, color=C_DARK_RULE, pt=0.75)

    add_text(slide, 0.78, 0.88, 6.0, 0.28, tag_str, size=11.0, color=C_TERRA, bold=True)
    add_text(slide, 0.76, 1.38, 2.5, 1.05, num_str, disp=True, size=62, color=C_TERRA, line_spacing=1.0)
    add_text(slide, 0.78, 2.54, 5.9, 1.25, cn_title, disp=True, size=32, color=C_CREAM_TEXT, line_spacing=1.24)
    add_text(slide, 0.78, 3.86, 5.8, 0.85, subtitle, size=13.0, color=C_DARK_MUTED, line_spacing=1.45)

    add_line(slide, 0.78, 4.86, 6.50, 4.86, color=C_DARK_RULE, pt=0.8)
    step_y = 0.37 if len(items) >= 5 else 0.44
    start_y = 5.00 if len(items) >= 5 else 5.08
    item_sz = 11.8 if len(items) >= 5 else 12.5
    for i, (code, label) in enumerate(items):
        by = start_y + i * step_y
        add_text(slide, 0.78, by, 1.15, 0.30, code, size=10.8, color=C_TERRA, bold=True)
        add_text(slide, 1.98, by, 4.70, 0.30, label, size=item_sz, color=C_CREAM_TEXT)

    add_line(slide, 0.78, 7.04, 12.55, 7.04, color=C_DARK_RULE, pt=0.7)
    add_text(slide, 0.78, 7.10, 6.0, 0.24, "2025–26 赛季 NBA 球员薪资回归分析", size=9.2, color=C_DARK_MUTED)
    add_text(slide, 10.55, 7.10, 2.0, 0.24, f"{slide_num:02d} / {TOTAL_SLIDES}", size=9.2, color=C_DARK_MUTED, align=PP_ALIGN.RIGHT)
    return slide


# ---------------------------------------------------------------------------
# Build All 36 Slides
# ---------------------------------------------------------------------------
def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # =======================================================================
    # P1: 封面页
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_PAMPAS)
    s1.shapes.add_picture(str(ASSET_DIR / "cover_court.png"), Inches(8.00), Inches(0.0), width=Inches(5.333), height=Inches(7.50))

    add_text(s1, 0.76, 0.66, 6.8, 0.28, "回归分析期末大作业   ·   2025–26 赛季", size=11.0, color=C_TERRA_DEEP, bold=True)
    add_line(s1, 0.76, 1.02, 7.25, 1.02, color=C_HAIRLINE, pt=0.8)

    add_text(s1, 0.74, 1.62, 6.8, 1.85, "2025–26 赛季 NBA\n球员薪资回归分析",
             disp=True, size=43, color=C_CHARCOAL, line_spacing=1.20)

    add_text(s1, 0.76, 3.68, 6.5, 1.10,
             "基于 431 名球员常规赛技术统计与当季薪资数据。\n依次完成描述性统计、双路径线性回归与诊断、高阶指标增量检验，以及 GAM / GAMLSS、XGBoost-TreeSHAP 拓展分析。",
             size=13.5, color=C_BODY, line_spacing=1.50)

    add_line(s1, 0.76, 5.56, 7.25, 5.56, color=C_HAIRLINE, pt=0.8)
    meta = [("分析样本", "431 名球员"), ("交叉验证", "10 × 5 折"), ("基准模型", "FGLS-WLS"), ("拓展模型", "GAMLSS / SHAP")]
    for i, (k, v) in enumerate(meta):
        mx = 0.76 + i * 1.64
        add_text(s1, mx, 5.70, 1.54, 0.26, k, size=10.0, color=C_MUTED, align=PP_ALIGN.CENTER)
        add_text(s1, mx, 5.98, 1.54, 0.34, v, size=12.0, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)

    add_text(s1, 0.76, 6.62, 6.5, 0.28, "2026 年 12 月", size=11.5, color=C_SUB)

    # =======================================================================
    # P2: 章节过渡页 · 01 背景与描述统计（Stage 1）
    # =======================================================================
    build_section_divider(
        prs, 2, 0, "01", "Stage 1 · 背景描述、数据清洗与描述性统计",
        "研究背景、数据清洗\n与描述性统计分析",
        "交代 NBA 劳资协议背景与 431 名球员样本清洗口径，梳理整体五阶段框架，并展示薪资分布、年龄轨迹、出场机会与相关性特征。",
        [
            ("P3–4", "选题背景、数据清洗与对数薪资设定"),
            ("P5", "候选变量分组与整体五阶段分析流程"),
            ("P6–7", "薪资分布、洛伦兹曲线与年龄薪资轨迹"),
            ("P8–9", "场均出场时间分布与基础指标相关性矩阵"),
        ],
        "section_q1_intro.png"
    )

    # =======================================================================
    # P3: 选题背景与研究内容（对称双栏纯文字）
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    top = add_chrome(s2, 3, 0, "选题背景与研究内容")
    cw2 = (CW - 0.48) / 2.0

    add_rect(s2, ML, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s2, ML, top + 0.14, ML + cw2, top + 0.14, color=C_TERRA_DEEP, pt=2.2)
    add_text(s2, ML + 0.34, top + 0.42, cw2 - 0.68, 0.36, "行业背景与数据特征", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s2, ML + 0.34, top + 0.88, ML + cw2 - 0.34, top + 0.88, color=C_HAIRLINE, pt=0.8)
    add_bullets(s2, ML + 0.34, top + 1.14, cw2 - 0.68, 3.85, [
        "NBA 劳资协议设有工资帽、新秀标准合同、老将底薪档位以及占工资帽 25%–35% 的顶薪条款，薪资受场上表现与制度条款双重约束。",
        "公开技术统计维度完整，涵盖得分、篮板、出场时间等传统统计，以及球权使用率、胜利贡献值、正负值等高阶统计。",
        "薪资分布高度右偏且存在明显异方差与非线性，适合系统检验经典回归诊断方法与分布拓展模型的实际表现。",
    ], size=13.5, line_spacing=1.45, space_after=18)

    rx = ML + cw2 + 0.48
    add_rect(s2, rx, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s2, rx, top + 0.14, rx + cw2, top + 0.14, color=C_NAVY, pt=2.2)
    add_text(s2, rx + 0.34, top + 0.42, cw2 - 0.68, 0.36, "本文主要研究内容", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s2, rx + 0.34, top + 0.88, rx + cw2 - 0.34, top + 0.88, color=C_HAIRLINE, pt=0.8)
    add_bullets(s2, rx + 0.34, top + 1.14, cw2 - 0.68, 3.85, [
        "围绕传统基础统计与高阶进阶统计分别独立建立线性回归模型，完成异方差修正、多重共线性检查、变量筛选与影响点诊断。",
        "通过嵌套模型联合 Wald 检验与 Holm 多重校正，定量评估在精简传统变量基础上并入 10 项高阶指标的增量价值。",
        "进一步引入条件分位数回归、GAM / GAMLSS 与 XGBoost-TreeSHAP，对比点预测精度与概率区间校准，并完成多项稳健性验证。",
    ], size=13.5, line_spacing=1.45, space_after=18, bullet_color=C_NAVY)

    # =======================================================================
    # P4: 数据清洗流程与因变量设定（居中 Hero 公式 + 原生矢量漏斗）
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    top = add_chrome(
        s3, 4, 0, "数据清洗流程与因变量设定",
        "数据来自 Basketball-Reference 常规赛总计表、高阶表与 Spotrac 2025–26 当季薪资表，读入环节附 SHA-256 校验。"
    )
    add_hero_formula(s3, top + 0.04, 1.34, "对数薪资因变量定义（将美元薪资换算为万美元后取自然对数，改善右偏分布）", "eq_p3_logsal.png", C_TERRA_DEEP)

    steps3 = [
        ("734 行", "原始技术统计表", "Totals 与 Advanced 表\n含转会球员分队拆分行", C_NAVY),
        ("582 人", "整季唯一球员", "删除 League Average 汇总\n仅保留每名球员整季汇总行", C_TEAL),
        ("442 人", "匹配当季薪资", "按姓名关联 Spotrac 薪资\n不混入 2026–27 赛季数据", C_TEAL),
        ("431 人", "最终分析样本", "剔除 MP < 100 分钟 11 人\n共 68 列，不做 3σ 删点", C_TERRA_DEEP),
    ]
    bw, gap = 2.68, 0.45
    sx0 = ML + (CW - (4 * bw + 3 * gap)) / 2.0
    for i, (bn, st_t, st_d, col) in enumerate(steps3):
        bx = sx0 + i * (bw + gap)
        by = top + 1.68
        add_rect(s3, bx, by, bw, 2.40, fill_color=C_TERRA_TINT if i == 3 else C_OATMEAL)
        add_line(s3, bx, by, bx + bw, by, color=col, pt=2.4)
        add_text(s3, bx, by + 0.24, bw, 0.56, bn, disp=True, size=28, color=col, align=PP_ALIGN.CENTER, line_spacing=1.0)
        add_text(s3, bx + 0.10, by + 0.94, bw - 0.20, 0.34, st_t, size=13.0, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
        add_text(s3, bx + 0.12, by + 1.34, bw - 0.24, 0.88, st_d, size=11.2, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.32)
        if i < 3:
            add_text(s3, bx + bw, by + 0.92, gap, 0.45, "→", size=22, color=C_MUTED, bold=True, align=PP_ALIGN.CENTER)

    add_text(s3, ML, top + 4.46, CW, 0.58,
             "样本为单赛季横截面数据，部分球员当季薪资签于此前年份，回归系数反映同季表现与当季薪资的条件相关关系。",
             size=12.0, color=C_SUB, align=PP_ALIGN.CENTER, line_spacing=1.35)

    # =======================================================================
    # P5: 变量体系与整体分析流程（原生矢量 5 阶段流程 + 变量说明表）
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    top = add_chrome(
        s4, 5, 0, "候选变量分组与整体分析流程",
        "所有模型均在统一 10 次重复 5 折交叉验证下评估样本外误差，权重与标准化参数全部在训练折内重新估计。"
    )
    stages4 = [
        ("Stage 1", "数据清洗与描述", "分布特征与基尼系数\n年龄与出场机会曲线\n相关性与共线性预警", C_NAVY),
        ("Stage 2", "双路径线性回归", "OLS 异方差三重检验\n两步 FGLS-WLS + HC3\n7 法筛选、VIF 与诊断", C_TERRA_DEEP),
        ("Stage 3", "高阶增量检验", "5 传统 + 10 高阶嵌套\nHC3 联合 Wald 检验\nHolm 校正与 VIF 检查", C_TERRA_DEEP),
        ("Stage 4", "拓展建模与稳健", "4.1 分位 · 4.2 GAM/GAMLSS\n4.3 XGBoost 与 TreeSHAP\n4.4 对比 · 4.5 稳健性", C_TEAL),
        ("Stage 5", "结论与应用", "核心驱动与解释边界\nGAMLSS 报价区间风控\nSHAP 排查与改进方向", C_CHARCOAL),
    ]
    sw, sg = 2.17, 0.31
    x0 = ML + (CW - (5 * sw + 4 * sg)) / 2.0
    for i, (tag, st_t, st_d, col) in enumerate(stages4):
        bx = x0 + i * (sw + sg)
        by = top + 0.14
        add_rect(s4, bx, by, sw, 2.78, fill_color=C_TERRA_TINT if i in (1, 2) else C_OATMEAL)
        add_line(s4, bx, by, bx + sw, by, color=col, pt=2.4)
        add_text(s4, bx, by + 0.18, sw, 0.28, tag, size=10.5, color=col, bold=True, align=PP_ALIGN.CENTER)
        add_text(s4, bx + 0.08, by + 0.50, sw - 0.16, 0.36, st_t, size=13.5, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
        add_line(s4, bx + 0.28, by + 0.94, bx + sw - 0.28, by + 0.94, color=C_HAIRLINE, pt=0.75)
        add_text(s4, bx + 0.12, by + 1.10, sw - 0.24, 1.50, st_d, size=11.0, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.40)
        if i < 4:
            add_text(s4, bx + sw, by + 1.15, sg, 0.42, "→", size=18, color=C_MUTED, bold=True, align=PP_ALIGN.CENTER)

    add_academic_table(
        s4, ML, top + 3.26, CW, 1.84,
        headers=["变量组", "包含候选变量", "量纲与含义说明"],
        rows=[
            ["传统候选（9 项）", "Age, Age_Centered_Sq, MPG, eFG%, avg_PTS / TRB / AST / STL / BLK", "年龄、场均出场时间、有效命中率及每分钟基础产出"],
            ["高阶候选（10+2 项）", "OWS, DWS, USG%, TRB% / AST% / STL% / BLK% / TOV%, OBPM, DBPM (+Age, Age_Centered_Sq)", "攻防胜利贡献值、球权与各项比率、百回合正负值"],
        ],
        col_widths=[2.15, 5.80, 4.14],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT],
        font_size=11.0, header_size=11.2
    )

    # =======================================================================
    # P6: 描述分析（一）薪资分布与集中程度（归入 Stage 1）
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    top = add_chrome(s5, 6, 0, "样本薪资分布与集中程度")
    add_picture_exact(s5, DESC_DIR / "01_薪资分布_档位.png", ML, top + 0.04, 7.10, 4.18)
    add_picture_exact(s5, DESC_DIR / "02_洛伦兹曲线.png", ML + 7.30, top + 0.04, CW - 7.30, 4.18)

    # Clean frameless 3-column summary (no heavy gray box!)
    cols5 = [
        ("严重右偏分布", "平均年薪 11.96M，中位数 6.02M，对数变换后均值与中位数均为 6.40。", C_NAVY),
        ("制度双峰结构", "2.45M 附近存在底薪与新秀聚集尖峰，50M 以上另现顶薪小峰。", C_TERRA_DEEP),
        ("高度集中特征", "基尼系数 0.561，前 10% 球员占 37.6% 总薪资，前 20% 占 59.8%。", C_TEAL),
    ]
    cw3 = (CW - 0.50) / 3.0
    for i, (ct, cd, cc) in enumerate(cols5):
        cx = ML + i * (cw3 + 0.25)
        add_line(s5, cx, top + 4.38, cx + cw3, top + 4.38, color=cc, pt=1.8)
        add_text(s5, cx, top + 4.48, cw3, 0.28, ct, size=12.2, color=C_CHARCOAL, bold=True)
        add_text(s5, cx, top + 4.78, cw3, 0.62, cd, size=11.2, color=C_BODY, line_spacing=1.30)

    # =======================================================================
    # P7: 描述分析（二）年龄与薪资
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    top = add_chrome(s6, 7, 0, "不同年龄组薪资中位数及四分位区间")
    add_picture_exact(s6, DESC_DIR / "04_年龄薪资曲线.png", ML, top + 0.14, 7.55, 5.05, align_h="left")

    add_margin_notes(s6, ML + 7.90, top + 0.42, CW - 7.90, [
        ("先升后降的生涯轨迹", "19–22 岁中位薪资 4.2M，23–25 岁因大批球员仍处新秀约期略降至 3.5M，26–28 岁升至 11.6M，29–31 岁达峰值 15.9M 后回落。", C_TERRA_DEEP),
        ("高龄组两极分化明显", "35 岁以上老将四分位带极宽（P75 约 35.8M，低端拿老将底薪），呈现显著群体内方差差异。", C_NAVY),
        ("对后续建模的启示", "年龄与薪资并非简单直线关系，后续回归需检验二次项与自然三次样条平滑效应。", C_TEAL),
    ])

    # =======================================================================
    # P8: 描述分析（三）出场时间与薪资
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    top = add_chrome(s7, 8, 0, "场均出场时间与当季薪资分布关系")
    add_picture_exact(s7, DESC_DIR / "07_分钟薪资机会曲线.png", ML, top + 0.14, 7.55, 5.05, align_h="left")

    add_margin_notes(s7, ML + 7.90, top + 0.42, CW - 7.90, [
        ("单调上升的轮换溢价", "场均出场时间（MPG）反映球队战术地位与教练信任，30 分钟以上主力核心薪资中枢显著抬升。", C_TEAL),
        ("低出场端呈漏斗型离散", "出场较少球员同时涵盖双向短约、老将底薪、首轮新秀与伤愈大合同，薪资跨度远大于主力群体。", C_TERRA_DEEP),
        ("直接指向条件异方差", "样本外残差波动随出场时间递减的直观形态，将在后续 FGLS-WLS 与 GAMLSS 尺度方程中得到定量验证。", C_NAVY),
    ])

    # =======================================================================
    # P9: 描述分析（四）基础指标相关性矩阵
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    top = add_chrome(s8, 9, 0, "基础指标与对数薪资的 Spearman 秩相关矩阵")
    add_picture_exact(s8, DESC_DIR / "09_相关性矩阵.png", ML, top + 0.08, 6.40, 5.20, align_h="left")

    add_margin_notes(s8, ML + 6.75, top + 0.36, CW - 6.75, [
        ("核心正相关排序", "与对数薪资秩相关最强的依次为场均分钟 MPG（0.66）、总得分 PTS（0.57）、每分钟得分 avg_PTS（0.55）与年龄 Age（0.35）。", C_NAVY),
        ("效率与防守单项单变量偏弱", "eFG%（0.02）及每分钟篮板、盖帽、抢断与薪资单变量相关均近零；同时 eFG% 与篮板（0.31）正相关、与助攻（−0.29）负相关，内外线角色混杂下需用多元模型分离净效应。", C_TERRA_DEEP),
        ("指标聚类与共线性预警", "总得分与场均分钟相关高达 0.85，每分钟篮板与盖帽达 0.61，MPG 与 avg_PTS 亦达 0.60；后续建模以每分钟产出替代赛季总计，并通过 VIF 检查共线性。", C_TEAL),
    ])

    # =======================================================================
    # P10: 章节过渡页 · 02 双路径线性回归（Stage 2a & 2b）
    # =======================================================================
    build_section_divider(
        prs, 10, 1, "02", "Stage 2 · 经典线性回归与诊断（课程核心）",
        "双路径线性回归、\n异方差与多重共线性诊断",
        "先梳理广义最小二乘、HC3 稳健标准误、VIF 与变量选择的理论基础，再在传统（Stage 2a）与高阶（Stage 2b）两条路径上依次完成估计、诊断与对比。",
        [
            ("P11–12", "理论基础（异方差修正、VIF、筛选准则与诊断检验）"),
            ("P13–15", "OLS 异方差修正、Stage 2a 变量筛选与方程估计"),
            ("P16–18", "Stage 2a 弹性解释、残差诊断与影响点留一检验"),
            ("P19–20", "Stage 2b 高阶路径建模及两条路径样本外结果比较"),
        ],
        "section_q2_court.png"
    )

    # =======================================================================
    # P11: 理论基础（一）异方差、FGLS-WLS 与 HC3
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    top = add_chrome(
        s10, 11, 1, "经典线性模型异方差问题与 FGLS-WLS、HC3 原理",
        "当误差项不满足同方差假设时，结合逆方差加权与稳健夹心协方差矩阵恢复估计有效性与推断可靠性。"
    )
    th1 = [
        ("异方差对 OLS 的影响", "eq_th_ols.png", C_NAVY,
         "异方差下 OLS 估计量仍保持无偏一致，但不再是最小方差线性无偏估计（非 BLUE）；常规标准误存在偏误，会导致 t 检验、F 检验和置信区间失效。"),
        ("两步 FGLS-WLS 原理", "eq_th_wls.png", C_TEAL,
         "先利用 OLS 残差拟合辅助方差方程估计各样本条件方差，再以逆方差为权重执行加权最小二乘，降低高波动样本的噪声影响以恢复估计效率。"),
        ("HC3 稳健夹心方差", "eq_th_hc3.png", C_TERRA_DEEP,
         "在 White 稳健方差矩阵中引入杠杆值校正项，对高杠杆观测给予保守调整；即使第一步方差方程存在轻度设定偏差，中小样本下仍可保证可靠推断。"),
    ]
    for i, (lbl, eqf, acc, desc) in enumerate(th1):
        ry = top + 0.08 + i * 1.74
        rh = 1.54
        add_rect(s10, ML, ry, 5.95, rh, fill_color=C_OATMEAL)
        add_line(s10, ML, ry, ML + 5.95, ry, color=acc, pt=2.2)
        add_text(s10, ML, ry + 0.10, 5.95, 0.28, lbl, size=12.0, color=acc, bold=True, align=PP_ALIGN.CENTER)
        add_formula_centered(s10, eqf, ML + 0.20, ry + 0.42, 5.55, rh - 0.50)

        rx = ML + 6.30
        rw = MR - rx
        add_line(s10, rx, ry, rx + rw, ry, color=C_HAIRLINE, pt=0.8)
        add_text(s10, rx, ry + 0.14, rw, rh - 0.18, desc, size=13.0, color=C_BODY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.42)

    # =======================================================================
    # P12: 理论基础（二）VIF、筛选准则、Cook's D 与 Wald 检验
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    top = add_chrome(
        s11, 12, 1, "多重共线性、变量筛选准则与诊断检验原理",
        "围绕共线性控制、复杂度惩罚、高影响点评估与嵌套增量检验建立规范线性建模检验体系。"
    )
    gw, gh = (CW - 0.42) / 2.0, 2.48
    th2 = [
        (0, 0, "方差膨胀因子（VIF）", "eq_th_vif.png", C_NAVY,
         "利用每个自变量对其余自变量做辅助回归的决定系数计算 VIF，度量多重共线性导致的系数方差放大倍数，通常以 5 和 10 为参考阈值。"),
        (0, 1, "信息准则与加权 Lasso 筛选", "eq_th_bic.png", C_TERRA_DEEP,
         "对比全子集 BIC / AIC / 加权调整 R²、逐步回归与加权 Lasso；BIC 对变量个数施加更严格惩罚，结合 10×5 折交叉验证防止样本内过拟合。"),
        (1, 0, "高影响点度量（Cook's Distance）", "eq_th_cook.png", C_TEAL,
         "综合学生化残差与帽子矩阵杠杆值衡量剔除单个样本对全体回归拟合的扰动，辅以留一法检查回归系数符号与幅度的稳定性。"),
        (1, 1, "嵌套 Wald 检验与 Holm 校正", "eq_th_wald.png", C_CHARCOAL,
         "在 HC3 稳健协方差下联合检验新增高阶变量组系数是否同时为零，并对多项单项检验采用 Holm–Bonferroni 校正控制族错误率。"),
    ]
    for r, c, title_c, eqf, acc, desc in th2:
        cx = ML + c * (gw + 0.42)
        cy = top + 0.06 + r * (gh + 0.24)
        add_rect(s11, cx, cy, gw, gh, fill_color=C_OATMEAL)
        add_line(s11, cx, cy, cx + gw, cy, color=acc, pt=2.2)
        add_text(s11, cx, cy + 0.14, gw, 0.30, title_c, size=13.5, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
        add_formula_centered(s11, eqf, cx + 0.24, cy + 0.48, gw - 0.48, 0.76)
        add_line(s11, cx + 0.36, cy + 1.32, cx + gw - 0.36, cy + 1.32, color=C_HAIRLINE, pt=0.75)
        add_text(s11, cx + 0.28, cy + 1.42, gw - 0.56, 0.98, desc, size=11.8, color=C_BODY, line_spacing=1.34)

    # =======================================================================
    # P13: 清晰两步因果结构：OLS 异方差检验 -> FGLS 修正与前后对比
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    top = add_chrome(
        s12, 13, 1, "全变量 OLS 异方差检验与两步 FGLS-WLS 修正",
        "两条路径的全变量 OLS 均呈现显著递减型异方差（低拟合薪资组残差波动显著更大），据此引入两步逆方差加权与 HC3 稳健推断。"
    )
    # Step 1 (Top): Clean 3-row heteroscedasticity table ONLY (no unrelated VIF, no pink-washed rows!)
    add_text(s12, ML, top + 0.00, CW, 0.28, "第一步  全变量 OLS 异方差检验结果（n = 431，三项检验均指向低薪端方差显著放大）",
             size=12.0, color=C_NAVY, bold=True)
    add_academic_table(
        s12, ML, top + 0.32, CW, 2.04,
        headers=["异方差检验方法", "传统 9 变量 OLS", "高阶 12 变量 OLS", "统计含义"],
        rows=[
            ["Breusch–Pagan 检验（LM / p）", "17.36  (p = 0.0434)", "27.00  (p = 0.0077)", "误差方差与解释变量显著相关"],
            ["Spearman 秩检验（r / p）", "−0.196  (p < 0.0001)", "−0.100  (p = 0.0377)", "拟合薪资越高，残差波动越小"],
            ["Goldfeld–Quandt（F / 递减 p）", "0.322  (p < 0.0001)", "0.394  (p < 0.0001)", "按拟合值排序，低值组方差约为高值组 2.5–3.1 倍"],
        ],
        col_widths=[3.25, 2.65, 2.65, 3.54],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
        highlight_rows=None,
        font_size=11.4, header_size=11.4
    )

    # Crisp causal transition arrow in center
    add_text(s12, ML, top + 2.46, CW, 0.34, "↓   据此对残差方差显式建模并实施两步 FGLS-WLS 加权修正",
             size=11.8, color=C_TERRA_DEEP, bold=True, align=PP_ALIGN.CENTER)

    # Step 2 (Bottom): Left = FGLS 2-step equation card | Right = Clean Before/After Fix summary
    lw12 = 6.25
    add_rect(s12, ML, top + 2.90, lw12, 2.30, fill_color=C_OATMEAL)
    add_line(s12, ML, top + 2.90, ML + lw12, top + 2.90, color=C_TEAL, pt=2.2)
    add_text(s12, ML, top + 3.04, lw12, 0.28, "两步 FGLS-WLS 权重构造方程（交叉验证中折内重估）",
             size=11.5, color=C_TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(s12, "eq_p12_fgls_stacked.png", ML + 0.25, top + 3.40, lw12 - 0.50, 1.62)

    rx12 = ML + lw12 + 0.42
    rw12 = MR - rx12
    add_rect(s12, rx12, top + 2.90, rw12, 2.30, fill_color=C_OATMEAL)
    add_line(s12, rx12, top + 2.90, rx12 + rw12, top + 2.90, color=C_TERRA_DEEP, pt=2.2)
    add_text(s12, rx12 + 0.28, top + 3.04, rw12 - 0.56, 0.28, "加权修正前后核心指标对比（传统 M1 五变量）",
             size=11.8, color=C_CHARCOAL, bold=True)
    add_bullets(s12, rx12 + 0.28, top + 3.44, rw12 - 0.56, 1.66, [
        [("BP 检验 p 值 ", False), ("0.0098 → 0.7438", True), ("（9 变量 OLS 为 0.0434 → 0.6313）。", False)],
        [("Spearman 检验 p 值 ", False), ("< 0.0001 → 0.8794", True), ("，残差波动平稳。", False)],
        [("折外 CV RMSE ", False), ("0.9585 → 0.9563", True), ("，配合 HC3 保障推断稳健。", False)],
    ], size=12.0, line_spacing=1.35, space_after=8)

    # =======================================================================
    # P14: Stage 2a 七种变量筛选方法对比（居中三线表 + 无框清爽结论）
    # =======================================================================
    s13 = prs.slides.add_slide(blank)
    top = add_chrome(
        s13, 14, 1, "Stage 2a 传统候选池七种变量筛选对比",
        "在固定 FGLS 权重下对比 7 种变量选择方法，并以 10×5 折交叉验证误差确定最终精简模型。"
    )
    add_academic_table(
        s13, ML, top + 0.22, CW, 3.30,
        headers=["候选模型", "入选筛选方法", "变量数 k", "加权 Adj R²", "BIC", "WLS 后 BP p", "最大 VIF", "CV RMSE"],
        rows=[
            ["M1（最终）", "全子集 BIC · 前进法 · 双向法", "5", "0.5841", "1149.60", "0.7438", "1.55", "0.9563"],
            ["M2", "后退法（+Age²）", "6", "0.5868", "1151.78", "0.5963", "1.57", "0.9616"],
            ["M3", "全子集 AIC（+Age², avg_BLK）", "7", "0.5879", "1155.75", "0.7267", "1.82", "0.9611"],
            ["M4", "加权 Adj R² · 加权 Lasso", "8", "0.5883", "1160.32", "0.7411", "1.83", "0.9629"],
        ],
        col_widths=[1.42, 3.16, 1.02, 1.35, 1.24, 1.38, 1.15, 1.37],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=[0],
        font_size=11.5, header_size=11.5
    )
    add_clean_footer_note(
        s13, top + 3.92,
        "五变量模型 M1（Age、eFG%、avg_PTS、avg_TRB、MPG）取得最低折外 RMSE（0.9563）与最优 BIC，且最大 VIF 仅 1.55。\n"
        "继续纳入 avg_BLK、avg_STL 或 Age² 仅令样本内加权 Adj R² 微增 0.004，反而导致折外预测误差上升。",
        h=0.96
    )

    # =======================================================================
    # P15: Stage 2a 最终回归方程与参数估计（顶部居中拟合公式 + 居中系数表）
    # =======================================================================
    s14 = prs.slides.add_slide(blank)
    top = add_chrome(
        s14, 15, 1, "Stage 2a 传统路径最终回归方程与参数估计",
        "五项核心解释变量在 1% 显著性水平下全部显著，折外 CV RMSE = 0.9563，CV R² = 0.4887。"
    )
    add_hero_formula(s14, top + 0.02, 1.24, "传统路径 M1 最终拟合方程（FGLS-WLS, n = 431）", "eq_fit_2a.png", C_TERRA_DEEP)

    add_academic_table(
        s14, ML, top + 1.46, CW, 3.36,
        headers=["解释变量", "回归系数", "HC3 标准误", "z 统计量", "p 值", "95% 置信区间", "单单位薪资变动*"],
        rows=[
            ["截距项", "2.2717", "0.4102", "5.54", "< 0.001", "[1.468, 3.076]", "—"],
            ["Age（岁）", "0.0778", "0.0089", "8.70", "< 0.001", "[0.060, 0.095]", "+8.1% / 岁"],
            ["eFG%（有效命中率）", "−2.0835", "0.7269", "−2.87", "0.0042", "[−3.508, −0.659]", "−18.8% / +0.10"],
            ["avg_PTS（分/分钟）", "2.4562", "0.3366", "7.30", "< 0.001", "[1.796, 3.116]", "+27.8% / +0.10"],
            ["avg_TRB（板/分钟）", "1.7634", "0.5055", "3.49", "0.0005", "[0.773, 2.754]", "+19.3% / +0.10"],
            ["MPG（分钟/场）", "0.0805", "0.0080", "10.10", "< 0.001", "[0.065, 0.096]", "+8.4% / 分钟"],
        ],
        col_widths=[2.38, 1.32, 1.32, 1.25, 1.25, 2.35, 2.22],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=None,
        font_size=11.4, header_size=11.4
    )
    add_text(s14, ML, top + 4.94, CW, 0.30,
             "*单单位薪资变动按 exp(β·Δx) − 1 计算，其中取值在 [0, 1] 的比例变量按 Δx = 0.10 换算；参数推断采用大样本 HC3 z 检验。",
             size=10.3, color=C_MUTED, align=PP_ALIGN.CENTER)

    # =======================================================================
    # P16: Stage 2a 边际弹性与 eFG% 负系数解释（60:40 横向编辑布局）
    # =======================================================================
    s15 = prs.slides.add_slide(blank)
    top = add_chrome(
        s15, 16, 1, "核心变量单单位薪资弹性与 eFG% 负系数解释",
        "控制其余变量不变时，年龄、出场时间、每分钟得分与篮板呈显著正向关联，有效命中率呈显著负向关联。"
    )
    add_picture_exact(s15, ASSET_DIR / "slide11_m1_elasticity.png", ML, top + 0.25, 7.10, 4.65, frame=False, pad=0.0, align_h="left")

    add_margin_notes(s15, ML + 7.45, top + 0.42, CW - 7.45, [
        ("单变量相关与偏效应反转", "eFG% 单变量秩相关仅为 +0.02，但在固定出场时间与每分钟得分的回归中系数变为 −2.0835（p = 0.0042）。", C_TERRA_DEEP),
        ("控产条件下的角色差异", "同等时间与得分下，高 eFG% 往往对应球权少、主要在篮下吃饼终结的蓝领内线，合同金额相对偏低。", C_NAVY),
        ("高薪持球核心的投射难度", "顶薪持球核心承担大量高难度外线干拔与自主进攻任务，命中率反而略低，但创造稀缺进攻价值。", C_TEAL),
    ])

    # =======================================================================
    # P17: Stage 2a 残差正态性与异方差修正诊断（居中大图 + 无框干净底注）
    # =======================================================================
    s16 = prs.slides.add_slide(blank)
    top = add_chrome(s16, 17, 1, "Stage 2a 残差分布与异方差修正诊断")
    add_picture_exact(s16, FIG_DIR / "2a_01_residual_diagnostics.png", ML, top + 0.02, CW, 4.35)
    add_clean_footer_note(
        s16, top + 4.48,
        "经 FGLS-WLS 加权后，BP 检验 p = 0.7438、Spearman 检验 p = 0.8794，异方差得到有效修正。\n"
        "加权残差分布直方图左尾轻度偏离对应极低薪双向与短约样本，属于真实合同结构，建模过程保留全部 431 名球员不做删点。",
        h=0.82
    )

    # =======================================================================
    # P18: Stage 2a Cook's D 高影响点与留一法敏感性（上下排版）
    # =======================================================================
    s17 = prs.slides.add_slide(blank)
    top = add_chrome(
        s17, 18, 1, "Stage 2a 高影响点诊断与留一法敏感性检验",
        "逐一剔除前 5 个 Cook's D 最大的样本后，五个变量的回归系数符号均未改变，最大相对变动不超过 9.45%。"
    )
    add_picture_exact(s17, FIG_DIR / "2a_02_influence_diagnostics.png", ML, top + 0.02, CW, 2.78)

    add_academic_table(
        s17, ML + 0.65, top + 2.98, CW - 1.30, 2.18,
        headers=["留一法剔除球员", "固定原权重最大变动", "重估权重最大变动", "五变量系数符号"],
        rows=[
            ["Tolu Smith", "9.45%", "8.08%", "全部保持不变"],
            ["Russell Westbrook", "9.34%", "9.11%", "全部保持不变"],
            ["Nick Smith Jr.", "7.68%", "8.64%", "全部保持不变"],
            ["Bez Mbeng / Charles Bassey", "7.56% / 6.71%", "7.01% / 7.75%", "全部保持不变"],
        ],
        col_widths=[3.20, 2.70, 2.70, 2.19],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=None,
        font_size=11.4, header_size=11.4
    )

    # =======================================================================
    # P19: Stage 2b 高阶路径拟合方程与参数估计（顶部居中公式 + 居中系数表）
    # =======================================================================
    s18 = prs.slides.add_slide(blank)
    top = add_chrome(
        s18, 19, 1, "Stage 2b 高阶统计量独立建模方程与参数估计",
        "在 12 项高阶候选变量上执行相同筛选流程，四法一致选出 4 变量模型 M1，最大 VIF 由全模型 5.78 降至 1.10。"
    )
    add_hero_formula(s18, top + 0.02, 1.24, "高阶路径 M1 最终拟合方程（FGLS-WLS + HC3, CV RMSE = 0.9901, CV R² = 0.4520）", "eq_fit_2b.png", C_NAVY)

    add_academic_table(
        s18, ML, top + 1.48, CW, 2.92,
        headers=["解释变量", "回归系数", "HC3 标准误", "t 统计量", "p 值", "95% 置信区间", "单单位薪资变动"],
        rows=[
            ["截距项", "1.8757", "0.3095", "6.06", "< 0.001", "[1.267, 2.484]", "—"],
            ["DWS（防守胜利贡献）", "0.4159", "0.0479", "8.69", "< 0.001", "[0.322, 0.510]", "+51.6% / 胜场"],
            ["STL%（抢断率）", "−0.2071", "0.0779", "−2.66", "0.0081", "[−0.360, −0.054]", "−18.7% / +1%"],
            ["USG%（球权使用率）", "0.1046", "0.0070", "14.91", "< 0.001", "[0.091, 0.118]", "+11.0% / +1%"],
            ["Age（岁）", "0.0890", "0.0092", "9.65", "< 0.001", "[0.071, 0.107]", "+9.3% / 岁"],
        ],
        col_widths=[2.48, 1.32, 1.32, 1.25, 1.25, 2.35, 2.12],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=None,
        font_size=11.4, header_size=11.4
    )
    add_text(s18, ML, top + 4.60, CW, 0.52,
             "高阶全模型中 OBPM 的 VIF 达 5.78，经筛选剔除后折外 RMSE 由 1.0012 改善至 0.9901；STL% 负系数同样源于无球防守替补与持球核心的角色分化，参数推断采用有限样本 HC3 t 检验。",
             size=11.2, color=C_SUB, align=PP_ALIGN.CENTER, line_spacing=1.30)

    # =======================================================================
    # P20: 传统路径与高阶路径结果比较（居中三线表 + 无框清爽结论）
    # =======================================================================
    s19 = prs.slides.add_slide(blank)
    top = add_chrome(
        s19, 20, 1, "传统路径与高阶路径回归结果比较",
        "统一 10×5 折交叉验证与诊断检验表明，精简传统五变量模型在预测精度与异方差修正上均优于独立高阶模型。"
    )
    add_academic_table(
        s19, ML + 0.40, top + 0.18, CW - 0.80, 3.55,
        headers=["评价维度", "传统路径 M1（5 变量）", "高阶路径 M1（4 变量）", "对比说明"],
        rows=[
            ["10×5 折 CV RMSE", "0.9563", "0.9901", "传统路径误差更低（−0.0338）"],
            ["10×5 折 CV MAE", "0.6947", "0.7232", "传统路径绝对误差更低（−0.0285）"],
            ["10×5 折 CV R²", "0.4887", "0.4520", "传统路径解释度高出 3.67 个百分点"],
            ["加权调整 R²", "0.5841", "0.5013", "传统路径样本内拟合亦明显占优"],
            ["WLS 后 BP 检验 p 值", "0.7438", "0.0315", "传统路径消除异方差，高阶仍有残余"],
            ["最终模型最大 VIF", "1.55", "1.10", "两条路径共线性均已有效控制"],
        ],
        col_widths=[2.80, 2.55, 2.55, 3.39],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
        highlight_rows=None,
        font_size=11.5, header_size=11.5
    )
    add_clean_footer_note(
        s19, top + 4.08,
        "传统路径直接包含反映轮换地位的 MPG 与基础得分产量，更贴近合同定价依据；高阶指标多为百回合速率，缺少出场时间锚定且对小样本更敏感。",
        h=0.82
    )

    # =======================================================================
    # P21: 章节过渡页 · 03 高阶增量检验（Stage 3）
    # =======================================================================
    build_section_divider(
        prs, 21, 2, "03", "Stage 3 · 高阶统计量增量信息检验",
        "高阶统计量增量检验\n与核心特征集决策",
        "衔接传统与高阶两条线性路径，通过嵌套模型 HC3 联合 Wald 检验、Holm 多重校正、配对交叉验证与 VIF 诊断，确定后续核心特征集合。",
        [
            ("P22", "模型 A → 模型 C 联合 Wald 检验与 Holm 多重校正"),
            ("P22", "10×5 折配对交叉验证样本外误差增益评估"),
            ("P22", "合并后 VIF 共线性代价与五核心变量锁定结论"),
        ],
        "section_q1_desc.png"
    )

    # =======================================================================
    # P22: Stage 3 增量检验：左大图 + 右表与无框结论
    # =======================================================================
    s20 = prs.slides.add_slide(blank)
    top = add_chrome(
        s20, 22, 2, "Stage 3 高阶统计量增量信息检验",
        "对比基准模型 A（5 传统）与扩充模型 C（5 传统 + 10 高阶），综合评估联合显著性、折外增益与共线性代价。"
    )
    # Left 53%: Large, un-squished paired CV comparison plot
    add_picture_exact(s20, FIG_DIR / "3_02_paired_cv_comparison.png", ML, top + 0.14, 6.45, 4.95, align_h="left")

    # Right 47%: Top compact 2-row Wald/Holm table + Bottom clean frameless 2-point takeaways
    rx20 = ML + 6.75
    rw20 = MR - rx20
    add_text(s20, rx20, top + 0.14, rw20, 0.28, "嵌套模型增量检验（模型 A → 模型 C，+10 高阶）",
             size=11.2, color=C_NAVY, bold=True)
    add_academic_table(
        s20, rx20, top + 0.46, rw20, 1.38,
        headers=["估计方法", "Wald χ²(10)", "联合 p", "Holm 显著", "ΔRMSE"],
        rows=[
            ["OLS + HC3", "28.04", "0.0018", "0 / 10", "−0.0130"],
            ["WLS + HC3", "22.79", "0.0116", "1 / 10*", "−0.0137"],
        ],
        col_widths=[1.26, 1.12, 0.92, 1.04, 1.00],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=None,
        font_size=10.8, header_size=10.8
    )

    add_margin_notes(s20, rx20, top + 2.08, rw20, [
        ("增量收益微弱且稳健单项极少", "加入 10 项高阶指标后折外 RMSE 仅降约 0.013（OLS 下 MAE 反升）；主口径 OLS+HC3 经 Holm 校正无单项显著（最小 p = 0.069），*WLS+HC3 下仅 STL% 显著（p = 0.027）。", C_TERRA_DEEP),
        ("合并导致严重多重共线性", "模型 C 中 TRB% 的 VIF 升至 284.8、avg_TRB 达 279.0、avg_PTS 达 107.3；兼顾简洁与泛化稳健，后续统一沿用传统五核心变量。", C_NAVY),
    ], title_size=12.2, body_size=11.2, gap=0.18)

    # =======================================================================
    # P23: 章节过渡页 · 04 拓展建模与稳健性（Stage 4.1–4.5）
    # =======================================================================
    build_section_divider(
        prs, 23, 3, "04", "Stage 4 · 拓展方法、模型对比与稳健性验证",
        "条件分位数、GAM/GAMLSS\n与 XGBoost-TreeSHAP",
        "在锁定的五核心变量上按 Stage 4.1 至 4.5 依次展开拓展建模、六类模型折外对比与四项稳健性验证。",
        [
            ("P24–25", "Stage 4.1 理论原理与五核心变量条件分位数回归"),
            ("P26–27", "Stage 4.2 GAM 光滑非线性与 GAMLSS 异方差尺度方程"),
            ("P28–30", "Stage 4.3 XGBoost 与精确 TreeSHAP 原理、全局及个案"),
            ("P31", "Stage 4.4 六类模型 10×5 折交叉验证统一对比"),
            ("P32", "Stage 4.5 四项稳健性与灵敏度检验"),
        ],
        "section_q3_court.png"
    )

    # =======================================================================
    # P24: 理论基础（三）条件分位数回归、GAM 与 GAMLSS
    # =======================================================================
    s22 = prs.slides.add_slide(blank)
    top = add_chrome(
        s22, 24, 3, "条件分位数回归、GAM 与 GAMLSS 理论原理",
        "依次从条件分布不同分位、均值光滑非线性与条件标准差参数化三个方向拓展经典线性回归。"
    )
    th3 = [
        ("条件分位数回归（QR）", "eq_th_qr.png", C_NAVY,
         "采用非对称绝对偏差损失估计不同薪资分位点（0.10 至 0.90）的边际斜率，不依赖正态与同方差假设，并利用 500 次配对 Bootstrap 检验跨分位斜率差。"),
        ("广义可加模型（GAM）", "eq_th_gam.png", C_TEAL,
         "对 Age、avg_PTS 与 MPG 使用自由度 df = 4 的自然三次样条刻画光滑非线性曲线，在边界节点外强制线性外推以控制方差并抑制过拟合。"),
        ("GAMLSS 位置与尺度建模", "eq_th_gamlss.png", C_TERRA_DEEP,
         "在同一似然框架下同时拟合条件均值方程与对数标准差方程，将异方差转化为可解释的参数结构，直接输出校准后的 90% 预测区间。"),
    ]
    for i, (lbl, eqf, acc, desc) in enumerate(th3):
        ry = top + 0.08 + i * 1.74
        rh = 1.54
        add_rect(s22, ML, ry, 5.95, rh, fill_color=C_OATMEAL)
        add_line(s22, ML, ry, ML + 5.95, ry, color=acc, pt=2.2)
        add_text(s22, ML, ry + 0.10, 5.95, 0.28, lbl, size=12.0, color=acc, bold=True, align=PP_ALIGN.CENTER)
        add_formula_centered(s22, eqf, ML + 0.20, ry + 0.42, 5.55, rh - 0.50)

        rx = ML + 6.30
        rw = MR - rx
        add_line(s22, rx, ry, rx + rw, ry, color=C_HAIRLINE, pt=0.8)
        add_text(s22, rx, ry + 0.14, rw, rh - 0.18, desc, size=13.0, color=C_BODY, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.42)

    # =======================================================================
    # P25: Stage 4.1 条件分位数回归（63:37 横向编辑布局：左大图 + 右无框旁注）
    # =======================================================================
    s23 = prs.slides.add_slide(blank)
    top = add_chrome(s23, 25, 3, "Stage 4.1 五核心变量条件分位数回归结果")
    add_picture_exact(s23, FIG_DIR / "4_1_01_quantile_profiles.png", ML, top + 0.14, 7.60, 5.00, align_h="left")

    add_margin_notes(s23, ML + 7.95, top + 0.42, CW - 7.95, [
        ("高薪分位点斜率呈趋缓趋势", "点估计显示 MPG（0.113 → 0.066）、avg_PTS（3.13 → 1.73）与 Age 斜率随分位升高逐渐变缓，符合顶薪工资帽封顶直觉。", C_NAVY),
        ("Bootstrap 检验未达统计显著", "500 次配对 Bootstrap 显示五个变量在 Q25 与 Q75 上的斜率差 95% 置信区间均包含 0，不构成显著跨分位分化。", C_TERRA_DEEP),
        ("建模重心转向均值与方差", "由此将拓展重点转向均值项的非线性光滑曲线（GAM）与残差条件方差结构（GAMLSS）。", C_TEAL),
    ])

    # =======================================================================
    # P26: Stage 4.2 GAM 光滑效应曲线（全宽全景图 + 下方无框 3 列要点）
    # =======================================================================
    s24 = prs.slides.add_slide(blank)
    top = add_chrome(
        s24, 26, 3, "Stage 4.2 GAM 与 GAMLSS 光滑非线性效应（df = 4）",
        "引入自然三次样条后，GAM 在统一 10×5 折交叉验证中取得最低折外 RMSE（0.9431）与最高折外 R²（0.5027）。"
    )
    add_picture_exact(s24, FIG_DIR / "4_2_01_gamlss_smooth_effects.png", ML, top + 0.02, CW, 3.62)

    cols24 = [
        ("Age 呈显著非对称倒 U 形", "Wald χ² = 25.92，Holm p = 0.00003\n30 岁前后见顶后平缓回落", C_TERRA_DEEP),
        ("自然三次样条优于 Age²", "线性加 Age² 后 WLS RMSE 由 0.9563 升至 0.9616\n说明年龄曲线并非对称抛物线", C_NAVY),
        ("得分轻度非线性、时间近直线", "avg_PTS 非线性检验 p = 0.0305（Holm 0.061）\nMPG 检验 p = 0.4210，整体接近线性", C_TEAL),
    ]
    cw3 = (CW - 0.50) / 3.0
    for i, (ct, cd, cc) in enumerate(cols24):
        cx = ML + i * (cw3 + 0.25)
        add_line(s24, cx, top + 3.84, cx + cw3, top + 3.84, color=cc, pt=1.8)
        add_text(s24, cx, top + 3.94, cw3, 0.30, ct, size=12.6, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
        add_text(s24, cx, top + 4.28, cw3, 0.90, cd, size=11.4, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.34)

    # =======================================================================
    # P27: Stage 4.2 GAMLSS 异方差尺度方程与概率校准
    # =======================================================================
    s25 = prs.slides.add_slide(blank)
    top = add_chrome(
        s25, 27, 3, "Stage 4.2 GAMLSS 异方差尺度方程与概率校准",
        "尺度方程定量刻画条件标准差随出场时间收缩的机制，有效改善概率区间的校准精度。"
    )
    # Left 55%: Large un-squished scale ratio chart
    add_picture_exact(s25, FIG_DIR / "4_2_02_gamlss_scale_ratio.png", ML, top + 0.14, 6.65, 4.95, align_h="left")

    # Right 45%: Top dual-equation formula card (GAMLSS + GAMLSS-Score) + Bottom frameless 2-point notes
    rx25 = ML + 6.95
    rw25 = MR - rx25
    add_rect(s25, rx25, top + 0.06, rw25, 2.16, fill_color=C_OATMEAL)
    add_line(s25, rx25, top + 0.06, rx25 + rw25, top + 0.06, color=C_TEAL, pt=2.2)

    add_text(s25, rx25 + 0.16, top + 0.14, rw25 - 0.32, 0.24,
             "GAMLSS 对数标准差拟合方程（标准化 Age 与 MPG）",
             size=10.2, color=C_TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(s25, "eq_fit_gamlss.png", rx25 + 0.14, top + 0.38, rw25 - 0.28, 0.54)

    add_line(s25, rx25 + 0.28, top + 0.98, rx25 + rw25 - 0.28, top + 0.98, color=C_HAIRLINE, pt=0.8)

    add_text(s25, rx25 + 0.16, top + 1.06, rw25 - 0.32, 0.24,
             "GAMLSS-Score 对数标准差拟合方程（9 变量 OLS 拟合分数）",
             size=10.2, color=C_TERRA_DEEP, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(s25, "eq_fit_gamlss_score.png", rx25 + 0.14, top + 1.30, rw25 - 0.28, 0.54)
    add_text(s25, rx25 + 0.14, top + 1.86, rw25 - 0.28, 0.28,
             "标准化 9 变量 OLS 拟合分数驱动，γ₁ = −0.3387（p < 0.0001，尺度比 0.713）",
             size=8.9, color=C_MUTED, align=PP_ALIGN.CENTER)

    add_margin_notes(s25, rx25, top + 2.38, rw25, [
        ("GAMLSS 揭示主力出场压缩波动", "MPG 尺度系数 −0.2043（p = 0.0016），每增 1 SD 残差标准差收缩 18.5%（尺度比 0.815），边缘替补离散度更大。", C_TEAL),
        ("GAMLSS-Score 融合九变量达最优校准", "以九变量拟合分数驱动尺度后，折外 NLL 降至全场最低 1.3162，90% 覆盖率 90.58%，区间宽度比 OLS 压缩 6.0%。", C_TERRA_DEEP),
    ], title_size=12.0, body_size=11.0, gap=0.18)

    # =======================================================================
    # P28: Stage 4.3 理论基础（四）XGBoost 与 TreeSHAP
    # =======================================================================
    s26 = prs.slides.add_slide(blank)
    top = add_chrome(
        s26, 28, 3, "Stage 4.3 XGBoost 梯度提升树与精确 TreeSHAP 归因原理",
        "在相同五核心变量上补充浅层树模型捕捉低阶特征交互，并借助精确 TreeSHAP 实现全局与个案可解释拆解。"
    )
    cw2 = (CW - 0.48) / 2.0

    add_rect(s26, ML, top + 0.10, cw2, 5.05, fill_color=C_OATMEAL)
    add_line(s26, ML, top + 0.10, ML + cw2, top + 0.10, color=C_NAVY, pt=2.2)
    add_text(s26, ML, top + 0.30, cw2, 0.36, "梯度提升树（XGBoost）", size=15.5, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(s26, "eq_th_xgb.png", ML + 0.28, top + 0.78, cw2 - 0.56, 0.90)
    add_line(s26, ML + 0.36, top + 1.80, ML + cw2 - 0.36, top + 1.80, color=C_HAIRLINE, pt=0.8)
    add_bullets(s26, ML + 0.32, top + 2.04, cw2 - 0.64, 2.90, [
        "基于二阶泰勒展开沿损失下降方向迭代叠加多棵回归树，并在目标函数中引入叶节点个数与权重 L2 正则项。",
        "设置树深 max_depth = 2、学习率 0.03、200 轮迭代，既能显式捕捉特征间二阶交互，又有效避免小样本过拟合。",
        "作为非参数对照模型，与 GAM / GAMLSS 交叉验证主要特征排序及交互效应。",
    ], size=12.8, line_spacing=1.40, space_after=12, bullet_color=C_NAVY)

    rx = ML + cw2 + 0.48
    add_rect(s26, rx, top + 0.10, cw2, 5.05, fill_color=C_OATMEAL)
    add_line(s26, rx, top + 0.10, rx + cw2, top + 0.10, color=C_TERRA_DEEP, pt=2.2)
    add_text(s26, rx, top + 0.30, cw2, 0.36, "精确 TreeSHAP 归因框架", size=15.5, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
    add_formula_centered(s26, "eq_th_shap.png", rx + 0.28, top + 0.78, cw2 - 0.56, 0.90)
    add_line(s26, rx + 0.36, top + 1.80, rx + cw2 - 0.36, top + 1.80, color=C_HAIRLINE, pt=0.8)
    add_bullets(s26, rx + 0.32, top + 2.04, cw2 - 0.64, 2.90, [
        "源自合作博弈论 Shapley 值，将每名球员的薪资预测精确分解为基准均值与五个特征边际贡献之和。",
        "满足局部准确性、对称性与一致性公理，避免传统树模型分裂增益重要性存在的尺度偏误。",
        "依托树路径结构可在多项式时间内精确计算全局贡献占比、二阶交互矩阵与个体预测瀑布图。",
    ], size=12.8, line_spacing=1.40, space_after=12, bullet_color=C_TERRA_DEEP)

    # =======================================================================
    # P29: Stage 4.3 TreeSHAP 全局特征贡献（全宽全景图 + 无框底注）
    # =======================================================================
    s27 = prs.slides.add_slide(blank)
    top = add_chrome(
        s27, 29, 3, "Stage 4.3 精确 TreeSHAP 全局特征贡献",
        "浅层 XGBoost（折外 RMSE = 0.9493, R² = 0.4962）的全局特征贡献排序与线性基准高度一致。"
    )
    add_picture_exact(s27, FIG_DIR / "4_3_01_shap_global_importance.png", ML, top + 0.04, CW, 4.10)
    add_clean_footer_note(
        s27, top + 4.34,
        "平均绝对 SHAP 贡献依次为 MPG 42.6%、Age 24.6%、avg_PTS 21.7%、avg_TRB 7.3% 与 eFG% 3.8%（前三项合计 88.9%）。\n"
        "最强二阶交互为 avg_PTS × MPG（均值 0.0837），说明得分效率需配合足够主力出场时间才能对应更高薪资。",
        h=0.88
    )

    # =======================================================================
    # P30: Stage 4.3 TreeSHAP 个案瀑布图（全宽全景图 + 无框 3 列案例说明）
    # =======================================================================
    s28 = prs.slides.add_slide(blank)
    top = add_chrome(
        s28, 30, 3, "Stage 4.3 三名代表性球员的 TreeSHAP 局部归因瀑布图",
        "以联盟均值基准（约 6.40）为起点逐项累加特征贡献，直观揭示合同定价吻合、旧约溢价与双向低薪来源。"
    )
    add_picture_exact(s28, FIG_DIR / "4_3_04_shap_waterfalls.png", ML, top + 0.02, CW, 3.68)

    cases28 = [
        ("Jalen Pickett（贴合预测）", "预测 5.401  ·  实际 5.403（残差 +0.0021）\n出场时间与年龄贡献准确对应当前轮换薪资", C_TEAL),
        ("Patrick Williams（最大正残差）", "预测 5.357  ·  实际 7.496（残差 +2.139）\n多年期续约合同锁定下的高薪与当季产出错配", C_TERRA_DEEP),
        ("Nick Smith Jr.（最大负残差）", "预测 5.554  ·  实际 0.277（残差 −5.277）\n记录年薪 1.32 万美元的短约口径导致大幅负残差", C_NAVY),
    ]
    cw3 = (CW - 0.50) / 3.0
    for i, (cn, cd, cc) in enumerate(cases28):
        cx = ML + i * (cw3 + 0.25)
        add_line(s28, cx, top + 3.86, cx + cw3, top + 3.86, color=cc, pt=1.8)
        add_text(s28, cx, top + 3.96, cw3, 0.30, cn, size=12.4, color=C_CHARCOAL, bold=True, align=PP_ALIGN.CENTER)
        add_text(s28, cx, top + 4.30, cw3, 0.90, cd, size=11.0, color=C_BODY, align=PP_ALIGN.CENTER, line_spacing=1.34)

    # =======================================================================
    # P31: Stage 4.4 六类模型统一 10×5 折交叉验证对比（上方全景条图 + 下方三线总表）
    # =======================================================================
    s29 = prs.slides.add_slide(blank)
    top = add_chrome(
        s29, 31, 3, "Stage 4.4 六类模型 10×5 折交叉验证折外表现对比",
        "引入非线性或树结构后四类拓展模型点预测精度均高于线性基准，GAM 点预测最优，GAMLSS-Score 概率区间校准最优。"
    )
    add_picture_exact(s29, FIG_DIR / "4_4_01_six_model_comparison.png", ML, top + 0.00, CW, 2.14)

    add_academic_table(
        s29, ML, top + 2.24, CW, 2.72,
        headers=["模型", "折外 RMSE", "折外 MAE", "折外 R²", "折外 NLL", "90% 区间覆盖率", "90% 区间宽度"],
        rows=[
            ["GAM（自然三次样条）", "0.9431", "0.6784", "0.5027", "1.3713", "92.41%", "2.975"],
            ["GAMLSS", "0.9444", "0.6779", "0.5014", "1.3542", "91.44%", "2.906"],
            ["GAMLSS-Score", "0.9460", "0.6781", "0.4997", "1.3162", "90.58%", "2.911"],
            ["XGBoost（depth = 2）", "0.9493", "0.6857", "0.4962", "—", "—", "—"],
            ["FGLS-WLS（基准线性）", "0.9563", "0.6947", "0.4887", "1.3219", "92.58%", "2.962"],
            ["OLS（基准线性）", "0.9585", "0.6949", "0.4864", "1.3841", "93.39%", "3.098"],
        ],
        col_widths=[2.78, 1.48, 1.48, 1.48, 1.48, 1.85, 1.54],
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        highlight_rows=[0, 2],
        font_size=11.0, header_size=11.0
    )
    add_text(s29, ML, top + 5.02, CW, 0.28,
             "*六类模型均值结构均基于五核心变量，GAMLSS-Score 与 FGLS-WLS 在尺度或方差子模型中另引入 9 变量辅助信息；XGBoost 不计算 NLL 与区间。",
             size=9.8, color=C_MUTED, align=PP_ALIGN.CENTER)

    # =======================================================================
    # P32: Stage 4.5 四项稳健性检验（58:42 横向编辑布局：左四合一图 + 右无框 4 条要点）
    # =======================================================================
    s30 = prs.slides.add_slide(blank)
    top = add_chrome(
        s30, 32, 3, "Stage 4.5 四项稳健性与灵敏度检验",
        "围绕极端低薪样本、年龄平方项设定、样条自由度与树深四项维度验证核心结论的稳定性。"
    )
    add_picture_exact(s30, FIG_DIR / "4_5_01_robustness_summary.png", ML, top + 0.08, 6.95, 5.10, align_h="left")

    add_margin_notes(s30, ML + 7.28, top + 0.02, CW - 7.28, [
        ("(a) 极端薪资截尾（仅训练集 2.5% / 97.5%）", "训练集截尾后，GAM（0.9481）与 GAMLSS 系列（Score 0.9488、GAMLSS 0.9490）稳居前三；XGBoost 略敏感（+0.0116）。", C_TEAL),
        ("(b) 线性模型加入 Age² 对比", "OLS 与 WLS 加平方项后折外 RMSE 均恶化（WLS 0.9563 → 0.9616），证实样条必要。", C_TERRA_DEEP),
        ("(c) 样条自由度（df = 2 至 5）", "df = 4 在点预测与校准间最均衡（NLL = 1.3542），df = 5 收益近乎见顶且 NLL 升至 1.3653。", C_NAVY),
        ("(d) XGBoost 树深（d = 1 至 3）", "depth = 2 折外误差最低（0.9493），三种深度下 SHAP 排序一致（ρ = 1.000）。", C_CHARCOAL),
    ], title_size=11.8, body_size=11.0, gap=0.10)

    # =======================================================================
    # P33: 章节过渡页 · 05 结论与应用（Stage 5）
    # =======================================================================
    build_section_divider(
        prs, 33, 4, "05", "Stage 5 · 结论、应用与改进",
        "主要结论、模型应用\n与后续改进方向",
        "总结各阶段回归与拓展建模的核心发现，阐明单季横截面数据的解释边界，并给出面向球队管理层的实际应用与改进思路。",
        [
            ("P34", "主要结论与模型解释边界（折外 R² 约 0.50）"),
            ("P35", "实际业务应用与后续改进方向"),
            ("P36", "致谢与课堂交流讨论"),
        ],
        "section_q4_court.png"
    )

    # =======================================================================
    # P34: 主要结论与模型解释边界（对称双栏纯文字）
    # =======================================================================
    s31 = prs.slides.add_slide(blank)
    top = add_chrome(s31, 34, 4, "主要结论与模型解释边界")
    cw2 = (CW - 0.48) / 2.0

    add_rect(s31, ML, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s31, ML, top + 0.14, ML + cw2, top + 0.14, color=C_TERRA_DEEP, pt=2.2)
    add_text(s31, ML + 0.32, top + 0.38, cw2 - 0.64, 0.36, "主要结论", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s31, ML + 0.32, top + 0.82, ML + cw2 - 0.32, top + 0.82, color=C_HAIRLINE, pt=0.8)
    add_bullets(s31, ML + 0.32, top + 1.04, cw2 - 0.64, 4.00, [
        "MPG、Age 与 avg_PTS 是与薪资关联最强的核心变量，合计贡献近九成 TreeSHAP 解释量；eFG% 负系数反映低球权蓝领与持球核心的角色差异。",
        "传统五变量模型的折外精度高于独立高阶模型；并入 10 项高阶指标后在主口径 OLS 下无单项通过 Holm 校正（WLS 下仅 STL% 显著），RMSE 仅降 0.013 且伴随严重多重共线性。",
        "年龄呈显著非对称倒 U 形，出场时间越长条件残差波动越小；GAM 与 GAMLSS-Score 分获点预测与区间校准最优。",
        "从 FGLS-WLS 消除异方差、留一法到四项稳健性检验，核心结论保持稳定。",
    ], size=12.4, line_spacing=1.36, space_after=11)

    rx = ML + cw2 + 0.48
    add_rect(s31, rx, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s31, rx, top + 0.14, rx + cw2, top + 0.14, color=C_NAVY, pt=2.2)
    add_text(s31, rx + 0.32, top + 0.38, cw2 - 0.64, 0.36, "模型解释边界（折外 R² 约 0.50）", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s31, rx + 0.32, top + 0.82, rx + cw2 - 0.32, top + 0.82, color=C_HAIRLINE, pt=0.8)
    add_text(s31, rx + 0.32, top + 1.04, cw2 - 0.64, 0.72,
             "各类线性、半参数与树模型的折外 R² 均停留在 0.50 左右，说明当季场上数据大致解释一半薪资对数变异，其余部分主要源于非当季因素。",
             size=12.6, color=C_CHARCOAL, bold=True, line_spacing=1.36)
    add_bullets(s31, rx + 0.32, top + 1.96, cw2 - 0.64, 3.05, [
        "多年期合同签约年份滞后，既有合同金额无法随球员当季状态或伤病即时重定价。",
        "劳资协议中的新秀标准合同、双向合同、老将底薪与顶薪档位对连续表现映射形成刚性截断。",
        "各球队薪资空间、奢侈税压力、季后赛履历与场外商业价值均位于常规赛统计之外。",
    ], size=12.6, line_spacing=1.38, space_after=13, bullet_color=C_NAVY)

    # =======================================================================
    # P35: 模型应用与后续改进方向（对称双栏纯文字）
    # =======================================================================
    s32 = prs.slides.add_slide(blank)
    top = add_chrome(s32, 35, 4, "模型应用与后续改进方向")
    cw2 = (CW - 0.48) / 2.0

    add_rect(s32, ML, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s32, ML, top + 0.14, ML + cw2, top + 0.14, color=C_TEAL, pt=2.2)
    add_text(s32, ML + 0.32, top + 0.38, cw2 - 0.64, 0.36, "实际业务应用", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s32, ML + 0.32, top + 0.82, ML + cw2 - 0.32, top + 0.82, color=C_HAIRLINE, pt=0.8)
    add_bullets(s32, ML + 0.32, top + 1.12, cw2 - 0.64, 3.80, [
        [("自由市场报价参考与风控", True), ("。GAMLSS 与 GAMLSS-Score 不仅给出预期薪资，还能结合球员出场时间、年龄或九变量拟合分数输出校准良好的 90% 预测区间；面对残差方差较大的边缘轮换球员，管理层可参考区间上下限谨慎报价以降低溢价风险。", False)],
        [("合同性价比筛查与风险排查", True), ("。结合模型残差与 TreeSHAP 个案瀑布图，可直观识别薪资偏高或偏低的具体指标来源，辅助球队在交易市场寻找低薪高产补强人选，或排查队内表现低于预期的风险合约。", False)],
    ], size=13.0, line_spacing=1.45, space_after=22, bullet_color=C_TEAL)

    rx = ML + cw2 + 0.48
    add_rect(s32, rx, top + 0.14, cw2, 5.10, fill_color=C_OATMEAL)
    add_line(s32, rx, top + 0.14, rx + cw2, top + 0.14, color=C_NAVY, pt=2.2)
    add_text(s32, rx + 0.32, top + 0.38, cw2 - 0.64, 0.36, "不足与改进方向", size=16.5, color=C_CHARCOAL, bold=True)
    add_line(s32, rx + 0.32, top + 0.82, rx + cw2 - 0.32, top + 0.82, color=C_HAIRLINE, pt=0.8)
    add_bullets(s32, rx + 0.32, top + 1.12, cw2 - 0.64, 3.80, [
        [("升级为多赛季面板数据", True), ("，将因变量改为新签合同年均薪资并与签约前 1–2 个赛季数据匹配，消除旧合同时间滞后干扰。", False)],
        [("补充制度与健康维度变量", True), ("，纳入选秀顺位、联盟球龄、伤病出勤史及球队奢侈税状态，进一步提高模型样本外解释度。", False)],
        [("拓展 GAMLSS 非高斯分布族", True), ("，针对极低薪端左偏重尾残差，尝试 Student-t 或偏正态分布族以改善左尾校准。", False)],
    ], size=13.0, line_spacing=1.42, space_after=16, bullet_color=C_NAVY)

    # =======================================================================
    # P36: 致谢页
    # =======================================================================
    s33 = prs.slides.add_slide(blank)
    set_slide_bg(s33, C_CHARCOAL)
    s33.shapes.add_picture(str(ASSET_DIR / "section_q4_court.png"), Inches(6.93), Inches(0.0), width=Inches(6.4), height=Inches(7.5))

    add_text(s33, 0.78, 0.68, 6.0, 0.28, "回归分析期末汇报   ·   交流与讨论", size=11.0, color=C_TERRA, bold=True)
    add_line(s33, 0.78, 1.04, 6.50, 1.04, color=C_DARK_RULE, pt=0.8)

    add_text(s33, 0.76, 1.90, 6.2, 1.55, "请大家批评指正",
             disp=True, size=44, color=C_CREAM_TEXT, line_spacing=1.22)

    add_text(s33, 0.78, 3.74, 5.8, 0.85,
             "2025–26 赛季 NBA 球员薪资回归分析报告\n完整代码、清洗数据与一键复现验证脚本已上传github仓库:\nhttps://github.com/nba-salary-lab/nba-salary-project",
             size=13.0, color=C_DARK_MUTED, line_spacing=1.48)

    add_line(s33, 0.78, 7.04, 12.55, 7.04, color=C_DARK_RULE, pt=0.7)
    add_text(s33, 0.78, 7.10, 6.0, 0.24, "回归分析期末大作业  ·  2026 年 12 月", size=9.2, color=C_DARK_MUTED)
    add_text(s33, 10.55, 7.10, 2.0, 0.24, f"{TOTAL_SLIDES} / {TOTAL_SLIDES}", size=9.2, color=C_DARK_MUTED, align=PP_ALIGN.RIGHT)

    # Automated copy quality audit
    forbidden = ["正面交锋", "对决", "爆炸", "警报", "夺冠", "四大", "三大", "两大", "拍脑袋", "FINAL BUZZER", "PLAYBOOK"]
    q_hits, colon_hits, word_hits = [], [], []
    for si, slide in enumerate(prs.slides, 1):
        for shp in slide.shapes:
            if shp.has_text_frame:
                txt = shp.text_frame.text
                if "？" in txt or "?" in txt:
                    q_hits.append((si, txt[:45]))
                if "：" in txt:
                    colon_hits.append((si, txt[:45]))
                for w in forbidden:
                    if w in txt:
                        word_hits.append((si, w, txt[:45]))
    assert not q_hits, f"Found question marks: {q_hits}"
    assert not colon_hits, f"Found colons: {colon_hits}"
    assert not word_hits, f"Found forbidden clichés: {word_hits}"

    # Clear default library metadata for formal submission
    cp = prs.core_properties
    cp.title = "2025–26 赛季 NBA 球员薪资回归分析"
    cp.subject = "回归分析期末大作业"
    cp.author = ""
    cp.comments = ""
    cp.last_modified_by = ""

    prs.save(str(OUT_PPTX))
    print(f"Successfully built refined {len(prs.slides)}-slide PPTX at: {OUT_PPTX}")
    print(f"Audit passed: question_marks={len(q_hits)}, colons={len(colon_hits)}, forbidden_words={len(word_hits)}")


if __name__ == "__main__":
    build_deck()
