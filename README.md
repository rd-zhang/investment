# Panic Strategy — 恐慌抄底与仓位管理回测

基于历史数据的 **恐慌抄底 / 仓位管理** 策略回测与可视化项目。支持美股与 A 股多标的，涵盖 Panic 混合、估值 DCA、网格、周期底手动等多种策略模式，并生成交互式 HTML 报告。

## 功能概览

- **多策略引擎**：Panic 混合、估值/周期 DCA、网格交易、周期底手动、买入持有基准
- **多资产覆盖**：NASDAQ100、标普 500、沪深 300、科创 50 及 16 个 A 股/ETF 标的
- **组合回测**：核心仓 (MA200) + 战术仓 + 储备 DCA，支持放宽规则对比
- **可视化报告**：Plotly 交互图表，K 线、买卖点、权益曲线、规则对比
- **执行清单**：可打印的交易执行清单，按策略分组

## 策略模式

| 模式 | 代码 | 适用场景 |
|------|------|----------|
| Panic 混合 | `panic` | 美股/A 股高 Beta；75% 底仓 + 25% 战术 |
| 估值 / 周期 DCA | `valuation` | 收息、能源、大宗；回撤分档加仓 |
| 网格交易 | `grid` | 新消费震荡区间 |
| 周期底手动 | `cycle_bottom` | 平时空仓，仅周期深跌分批买入 |
| 买入持有 | `buy_hold` | 基准对比 |

策略逻辑集中在 [`src/panic_strategy/strategy_modes.py`](src/panic_strategy/strategy_modes.py)，各标的推荐策略见 `ASSET_SPECS`。

## 快速开始

### 环境要求

- Python 3.11+
- Conda（推荐）

### 安装

```bash
git clone <repo-url>
cd my_panic_strategy

conda env create -f environment.yml
conda activate panic_strategy
```

依赖：`pandas`、`numpy`、`matplotlib`、`plotly`、`akshare`。

### 更新数据

```bash
python scripts/download_data.py
```

### 运行回测与生成报告

```bash
# 多策略模式对比报告（16 标的）
python scripts/generate_multi_asset_strategy_modes_report.py

# 可打印交易执行清单
python scripts/generate_multi_asset_execution_checklist.py

# 控制台摘要
PYTHONPATH=src python -m panic_strategy.strategy_modes

# 其他报告
python scripts/experiments/generate_nasdaq_dual_signal_report.py                  # → report/experiments/nasdaq_dual_signal_report.html
python scripts/experiments/generate_nasdaq_portfolio_allocation_report.py        # → report/experiments/nasdaq_portfolio_allocation_report.html
python scripts/experiments/compare_nasdaq_relaxed_entry_rules.py                # → report/experiments/nasdaq_relaxed_entry_rules_comparison.html
python scripts/experiments/generate_four_etf_panic_weight_report.py             # → report/experiments/four_etf_panic_weight_report.html
python scripts/generate_global_asset_holding_period_heatmap_report.py           # → report/global_asset_holding_period_heatmap_report.html
```

报告输出到 [`report/`](report/) 目录，浏览器直接打开 HTML 文件即可。

## 项目结构

```
my_panic_strategy/
├── historical_data/          # 历史 OHLCV CSV（UTF-8-BOM）
├── report/                   # 生成的 HTML 报告
├── src/panic_strategy/       # 核心策略与回测引擎
├── scripts/                  # 数据下载、报告生成、规则对比脚本
├── docs/                     # 文件索引与 AI 交接文档
├── environment.yml
└── README.md
```

## 架构示意

```
historical_data/*.csv
        ↓
strategy_engine / portfolio_strategy / backtest_panic_strategy
        ↓
multi_asset_engine / strategy_modes
        ↓
scripts/generate_*.py  →  report/*.html
```

## 覆盖标的

| 类别 | 标的 |
|------|------|
| 指数 / ETF | NASDAQ100、标普 500、沪深 300、科创 50、创业板 ETF |
| 收息 / 周期 | 长江电力、牧原、温氏、中国海油、中国神华、紫金矿业 |
| 高 Beta / 成长 | 宁德时代、比亚迪、东方财富 |
| 新消费 | 东鹏饮料、珀莱雅 |

完整列表与数据文件对应关系见 [`docs/文件说明.md`](docs/文件说明.md)。

## 免责声明

本项目仅供 **学习与研究** 使用，不构成任何投资建议。历史回测结果不代表未来表现，实盘交易请自行评估风险。

## License

MIT（如无特殊说明，可按需补充）
