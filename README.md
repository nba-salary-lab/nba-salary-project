# NBA 2025–26 球员薪资回归研究

本项目研究 2025–26 赛季 431 名 NBA 球员的同季比赛表现与薪资之间的条件关联，并在统一重复交叉验证框架下系统比较传统线性回归、高阶指标回归、分位数回归、GAM、GAMLSS 与 XGBoost-TreeSHAP 的样本外表现。

核心统计建模与可视化函数封装在 `src/nba_salary/` 中，可通过 `scripts/` 命令行一键运行或通过 `notebooks/` 主控程序交互审阅。

---

## 研究阶段与编号规范

仓库中的脚本名称（`run_stage_*.py`）、输出表格（`outputs/tables/`）以及图表文件名（`outputs/figures/`）统一采用与报告章节一一对应的前缀编号：

| 编号前缀 | 对应研究章节 | 核心内容说明 |
| :--- | :--- | :--- |
| `1` | 数据概述与描述性统计 | 保留给描述性分析与探索性可视化（独立于建模主线，可按需接入） |
| `2a` | 传统统计量回归 | 9 项传统变量 OLS → 异方差诊断 → FGLS-WLS → 七种筛选 → 10×5 折 CV → 五变量核心模型 M1 与影响点分析 |
| `2b` | 高阶统计量回归 | 与 `2a` 并行：12 项高阶候选变量（10 高阶指标 + 年龄/年龄平方）的完整九步回归与筛选流程 |
| `3` | 高阶统计量增量信息检验 | 衔接 `2a` 与 `2b`：跨组相关、FWL 残差化、OLS/WLS+HC3 联合 Wald 检验与 50 折配对验证 |
| `4` | 条件分位数回归 | 0.10 / 0.25 / 0.50 / 0.75 / 0.90 五个分位点估计及 0.25 vs 0.75 配对 Bootstrap 差值检验 |
| `5` | 创新方法建模 | `5.1–5.2` GAM（自然三次样条）与 GAMLSS（位置–尺度模型）；`5.3–5.4` XGBoost 与精确 TreeSHAP 归因 |
| `6` | 灵敏度与稳健性检验 | `6.1` 极端薪资截尾、`6.2` 年龄平方项、`6.3` 样条自由度（df=2..5）、`6.4` 树深度（depth=1..3） |

例如：`outputs/figures/5_01_gamlss_smooth_effects.png` 对应第 5 章第 1 张图，`outputs/tables/2a_final_m1_coef.csv` 对应第 2A 节最终模型系数表。

---

## 目录结构

```text
nba_salary_project/
├── data/                                    # 清洗完成的分析数据集（431 × 68）
│   └── 筛选后数据_2025-26薪资_431-v2.xlsx
├── src/nba_salary/                          # 核心统计与可视化库
│   ├── config.py                            # 路径、数据校验基准、特征池、随机种子与绘图主题
│   ├── data.py                              # 数据读取、完整性与量纲核查、基础摘要
│   ├── stats_utils.py                       # OLS/WLS(HC3)、FGLS 方差权重、异方差/VIF/影响点诊断
│   ├── cv.py                                # 统一重复 K 折交叉验证引擎（点预测与概率分布预测）
│   ├── selection.py                         # 固定权重下的七种变量筛选引擎
│   ├── linear_pipeline.py                   # 线性回归九步流水线（驱动 Stage 2A 与 2B）
│   ├── incremental.py                       # Stage 3：高阶统计量增量信息检验（FWL / Wald / 配对CV）
│   ├── quantile.py                          # Stage 4：条件分位数回归与配对 Bootstrap
│   ├── nonlinear.py                         # Stage 5.1–5.2：GAM（自然三次样条）与 GAMLSS（位置-尺度）
│   ├── tree_shap.py                         # Stage 5.3–5.4：XGBoost 与精确 TreeSHAP 归因
│   ├── robustness.py                        # Stage 6：四项灵敏度分析与稳健性检验
│   └── plotting/                            # 可视化绘图子包
│       ├── linear_plots.py
│       ├── nonlinear_plots.py
│       └── shap_plots.py
├── scripts/                                 # 可执行脚本入口
│   ├── run_all.py                           # 一键运行全部阶段并输出表格与图表
│   ├── run_stage_2a_base.py                 # 单独运行 Stage 2A（传统统计量回归）
│   ├── run_stage_2b_adv.py                  # 单独运行 Stage 2B（高阶统计量回归）
│   ├── run_stage_3_incr.py                  # 单独运行 Stage 3（高阶增量检验）
│   ├── run_stage_4_qr.py                    # 单独运行 Stage 4（分位数回归）
│   ├── run_stage_5_innov.py                 # 单独运行 Stage 5（GAM/GAMLSS & XGBoost-SHAP）
│   ├── run_stage_6_robust.py                # 单独运行 Stage 6（稳健性检验）
│   └── verify_repro.py                      # 全流水线核心指标自检脚本
├── notebooks/
│   └── NBA球员薪资回归_主控程序.ipynb        # 模块化交互式展示 Notebook
├── outputs/                                 # 运行生成的 CSV 表格与 300dpi PNG 图表
├── report/                                  # Word 完整报告目录
└── slides/                                  # 课堂展示 PPT 目录
```

---

## 快速运行

### 1. 一键运行全部流水线（生成全部表格与图表）
```powershell
python scripts/run_all.py
```

也可以仅运行指定阶段，或跳过耗时的 500 次分位数 Bootstrap：
```powershell
python scripts/run_all.py --stages 2a 2b 3
python scripts/run_all.py --skip-boot
```

### 2. 单独运行某一阶段
```powershell
python scripts/run_stage_2a_base.py
python scripts/run_stage_2b_adv.py
python scripts/run_stage_3_incr.py
python scripts/run_stage_4_qr.py
python scripts/run_stage_5_innov.py
python scripts/run_stage_6_robust.py
```

### 3. 运行全流水线指标自检
```powershell
python scripts/verify_repro.py
```

### 4. 交互式审阅
打开 `notebooks/NBA球员薪资回归_主控程序.ipynb` 并按顺序运行单元格，即可查看完整文字解读、核心统计表与可视化图表。

---

## 说明

- 输入数据为 `data/筛选后数据_2025-26薪资_431-v2.xlsx`（431 行 × 68 列），加载时自动执行 SHA-256 哈希与完整性校验；描述性统计模块可直接在 `src/nba_salary/data.py` 中扩展。
- 交叉验证采用 10 次重复 5 折设计（Stage 2A / 3 / 4–6 基础种子 `2026`，Stage 2B 独立种子 `20261130`）；XGBoost 的 TreeSHAP 归因与交互矩阵直接通过 `xgboost` 内置的精确算法（`pred_contribs` / `pred_interactions`）计算。
