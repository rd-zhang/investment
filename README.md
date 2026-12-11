# Panic Strategy — 恐慌抄底与多策略仓位管理回测

基于历史行情与宏观利率数据的**恐慌抄底 / 仓位管理 / 周期验证**量化研究仓库。覆盖美股宽基、A 股指数/ETF 与行业龙头共 16 个核心标的，以及 14 个全球大类资产持有期热力图与宏观专项验证。

## 文档导航

- **[策略库](docs/策略库.md)**：仓库全部已实现策略档案（S01~S10，持续新增）
- **[核心策略与实证结论](docs/策略与结论.md)**：策略回测表现、16 标的对比、VIX>35 与美联储周期实证结论
- **[投资标的池](docs/投资标的池.md)**：个人自选股档案、代码/市场归属、历史数据状态与策略映射
- **[项目文件与数据索引](docs/文件说明.md)**：核心引擎、脚本、报告、历史数据时间范围与数据源清单
- **[AI 协作与研究规范](docs/AI_HANDOFF.md)**：新标的/新策略研究流程、数据更新与验证约定

## 策略模式概览

| 模式 | 代码 | 适用场景 |
|---|---|---|
| Panic 混合 | `panic` | 美股/A 股宽基与高 Beta 成长；75% 底仓 + 25% 战术 |
| 估值 / 周期 DCA | `valuation` | 收息、能源、猪周期、大宗；回撤分档加仓 |
| 网格交易 | `grid` | 震荡区间标的 |
| 周期底手动 | `cycle_bottom` | 平时空仓，仅周期深跌分批买入（如温氏） |
| 买入持有 | `buy_hold` | 对照基准 |

## 快速开始

### 环境准备

本地可直接使用 `.venv/bin/python`（Python 3.11），或通过 Conda 创建环境：

```bash
conda env create -f environment.yml
conda activate panic_strategy
```

### 更新数据

```bash
python scripts/download_data.py             # A 股 / ETF（akshare）
python scripts/download_vix_spx_history.py  # VIX + 标普500 全历史（CBOE）
python scripts/download_macro_index_data.py # 联邦基金利率 + 美债收益率（FRED）+ 上证指数
```

### 运行回测与生成报告

```bash
# 控制台输出 16 标的 × 5 模式回测摘要
PYTHONPATH=src .venv/bin/python -m panic_strategy.strategy_modes

# 生成主报告（输出到 report/）
.venv/bin/python scripts/generate_multi_asset_strategy_modes_report.py
.venv/bin/python scripts/generate_multi_asset_execution_checklist.py
.venv/bin/python scripts/generate_global_asset_holding_period_heatmap_report.py

# 运行专项实验（输出到 report/experiments/）
.venv/bin/python scripts/experiments/backtest_vix35_panic_claim.py
.venv/bin/python scripts/experiments/fed_rate_cycles_report.py
```

其余专项脚本及对应输出见 [`docs/文件说明.md`](docs/文件说明.md)。

## 项目结构

```text
my_strategy/
├── historical_data/      # 历史行情与宏观 CSV（UTF-8-BOM）
├── heatmap_data/         # 全球资产热力图价格缓存与收益矩阵
├── src/panic_strategy/   # 核心策略与回测引擎
├── scripts/              # 数据下载、主报告与专项实验脚本
├── report/               # 生成的静态 HTML / CSV / PNG 报告
├── docs/                 # 策略结论、文件索引与 AI 协作规范
├── environment.yml
└── README.md
```

## 免责声明

本项目仅供**学习与研究**使用，不构成任何投资建议。历史回测结果不代表未来表现，实盘交易请自行评估风险。
