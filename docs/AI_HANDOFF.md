# AI 协作与研究工作流规范

本文件用于指导后续对话快速接入 `my_strategy`（远程 `my_panic_strategy`）仓库，确保每次针对**新策略或新标的**的研究都能持续更新历史数据、严谨计算并给出可复现的 solid 结论。

---

## 一、启动检查

进入新对话或开始新研究前，优先确认当前代码与数据状态：

1. 阅读 [`docs/策略与结论.md`](策略与结论.md)（了解已有策略与已验证结论）和 [`docs/文件说明.md`](文件说明.md)（了解文件位置与数据时间范围）。
2. 检查运行环境：优先使用 `.venv/bin/python`（Python 3.11，已安装 `pandas`、`numpy`、`matplotlib`、`plotly`、`akshare`、`requests` 等依赖）。
3. 检查工作区状态：`git status --short --branch`。

---

## 二、新策略 / 新标的研究标准流程

当用户提出新的策略想法、市场传闻验证或新标的评估时，按以下步骤执行：

### 1. 数据对齐与更新
- **检查现有数据**：先确认 `historical_data/` 中是否已有该标的或宏观指标，以及最新日期是否满足当前时间需求。
- **获取/更新历史数据**：
  - A 股 / 港股 / ETF：优先使用 `akshare`（参考 `scripts/download_data.py` 格式，统一保存为 `UTF-8-BOM`、中文列名 `日期,收盘,开盘,高,低,交易量,涨跌幅`）。
  - 美股 / VIX / 宏观利率：优先使用 CBOE、FRED、Yahoo Finance 等官方或稳定公开数据源（参考 `scripts/download_vix_spx_history.py` 与 `scripts/download_macro_index_data.py`）。
- **数据清洗检查**：注意复权方式（A 股默认前复权 `qfq`）、缺失值、停牌日或早期异常涨跌幅（参考 `strategy_modes.py` 中的 `_clean_df`）。

### 2. 可复现回测与量化验证
- 专项验证脚本放入 `scripts/experiments/`，报告与明细 CSV/PNG 输出到 `report/experiments/`。
- 涉及核心策略引擎改动时，放入 `src/panic_strategy/` 并保持与 `strategy_modes.py` 接口一致。
- **避免过拟合与幸存者偏差**：
  - 尽量使用全历史长周期数据，而非仅截取最近几年牛市。
  - 不仅看胜率和总收益，必须同时给出 **CAGR、最大回撤、Calmar 比率、持有期最深浮亏、交易次数/资金利用率** 以及与**买入持有（或随机持有）**的对照。
  - 对关键阈值（如 VIX 阈值、回撤档位、持有期）做**参数敏感性测试**，确认结论不是单一参数的巧合。

### 3. 沉淀结论与同步文档
- 每次产出 solid 结论后，将核心数据结论追加更新到 [`docs/策略与结论.md`](策略与结论.md)。
- 新增的数据文件、脚本或报告同步登记到 [`docs/文件说明.md`](文件说明.md)。

---

## 三、仓库维护约定

- **HTML 报告与数据**：`report/` 下的静态 HTML 报告、`heatmap_data/` 与 `historical_data/` 均需保留，不要加入 `.gitignore`。
- **Git 提交**：提交前检查 `git status` 与 `git diff`；除非用户明确要求，不要主动执行 `git push`。
- **免责声明**：所有对外报告与说明保持“仅供研究，不构成投资建议”原则。
