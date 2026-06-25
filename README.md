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

策略逻辑集中在 [`strategy_modes.py`](strategy_modes.py)，各标的推荐策略见 `ASSET_SPECS`。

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

依赖：`pandas`、`numpy`、`matplotlib`、`plotly`。下载 A 股数据时需额外安装 `akshare`：

```bash
pip install akshare
```

### 更新数据

```bash
python download_data.py
```

### 运行回测与生成报告

```bash
# 多策略模式对比报告（16 标的）
python generate_strategy_modes_report.py

# 可打印交易执行清单
python generate_execution_checklist.py

# 控制台摘要
python strategy_modes.py

# 其他报告
python generate_visualization.py          # → report/strategy_report.html
python generate_portfolio_report.py       # → report/portfolio_report.html
python compare_relaxed_rules.py           # → report/rule_comparison.html
python generate_multi_asset_report.py     # → report/multi_asset_report.html
```

报告输出到 [`report/`](report/) 目录，浏览器直接打开 HTML 文件即可。

## 项目结构

```
my_panic_strategy/
├── historical_data/          # 历史 OHLCV CSV（UTF-8-BOM）
├── report/                   # 生成的 HTML 报告
├── backtest_panic_strategy.py    # NASDAQ + VIX 单策略回测
├── strategy_engine.py            # 数据加载、双信号恐慌买卖
├── portfolio_strategy.py         # 组合引擎（核心仓 + 战术仓 + DCA）
├── multi_asset_engine.py         # 多资产 ETF 回测
├── strategy_modes.py             # 多策略引擎与标的配置
├── download_data.py              # A 股/ETF 数据下载
├── generate_*.py                 # 报告生成脚本
├── compare_relaxed_rules.py      # 规则变体对比
├── environment.yml
└── 文件说明.md                   # 详细文件索引（中文）
```

## 架构示意

```
historical_data/*.csv
        ↓
strategy_engine / portfolio_strategy / backtest_panic_strategy
        ↓
multi_asset_engine / strategy_modes
        ↓
generate_*.py  →  report/*.html
```

## 覆盖标的

| 类别 | 标的 |
|------|------|
| 指数 / ETF | NASDAQ100、标普 500、沪深 300、科创 50、创业板 ETF |
| 收息 / 周期 | 长江电力、牧原、温氏、中国海油、中国神华、紫金矿业 |
| 高 Beta / 成长 | 宁德时代、比亚迪、东方财富 |
| 新消费 | 东鹏饮料、珀莱雅 |

完整列表与数据文件对应关系见 [`文件说明.md`](文件说明.md)。

## 免责声明

本项目仅供 **学习与研究** 使用，不构成任何投资建议。历史回测结果不代表未来表现，实盘交易请自行评估风险。

## License

MIT（如无特殊说明，可按需补充）
