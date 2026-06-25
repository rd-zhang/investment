# AI Handoff Guide

本文件用于在当前对话 token 达到上限、需要开启新对话时，帮助新的 AI 快速理解 `my_panic_strategy` 工程、已完成事项与后续 TODO。

## 项目位置

```bash
cd my_panic_strategy
```

当前主要工作分支：

```bash
dev
```

## 项目概览

`my_panic_strategy` 是一个“恐慌抄底 / 仓位管理策略”的 Python 回测与可视化项目。

核心特点：

- 历史行情数据位于 `historical_data/`。
- 回测与策略逻辑位于 `src/panic_strategy/`。
- 可执行脚本位于 `scripts/`。
- 报告输出到 `report/`，均为可直接用浏览器打开的静态 HTML。
- 图表主要使用 Plotly CDN。
- 项目已包含中文文件索引 `docs/文件说明.md`。
- 已新增 GitHub README：`README.md`。

## 核心文件

建议新对话中的 AI 优先阅读以下文件：

```bash
README.md
docs/文件说明.md
src/panic_strategy/strategy_modes.py
environment.yml
```

重要脚本说明：

- `src/panic_strategy/backtest_panic_strategy.py`：早期 NASDAQ100 + VIX 单策略回测，包含参数网格搜索与 `Trade` 数据结构。
- `src/panic_strategy/strategy_engine.py`：数据加载、双信号恐慌买卖、MA200 趋势、买入持有基准。
- `src/panic_strategy/portfolio_strategy.py`：组合引擎，核心仓 + 战术仓 + 储备 DCA。
- `src/panic_strategy/multi_asset_engine.py`：多资产 ETF 回测。
- `src/panic_strategy/strategy_modes.py`：多策略主引擎，包含 Panic、估值 DCA、网格、周期底手动、买入持有等模式，以及 16 个标的配置。
- `scripts/generate_*.py`：生成各类 HTML 报告。
- `scripts/download_data.py`：使用 akshare 下载 A 股 / ETF 数据。

## 策略模式

项目当前包含以下策略模式：

| 模式 | 代码 | 适用场景 |
|------|------|----------|
| Panic 混合 | `panic` | 美股 / A 股高 Beta，75% 底仓 + 25% 战术 |
| 估值 / 周期 DCA | `valuation` | 收息、能源、大宗，回撤分档加仓 |
| 网格交易 | `grid` | 新消费震荡区间 |
| 周期底手动 | `cycle_bottom` | 平时空仓，仅周期深跌分批买入 |
| 买入持有 | `buy_hold` | 基准对比 |

策略逻辑集中在 `src/panic_strategy/strategy_modes.py`，各标的推荐策略见 `ASSET_SPECS`。

## 已完成事项

1. 已理解项目结构与主要脚本职责。
2. 已生成 `README.md`，内容包括：
   - 项目简介
   - 功能概览
   - 策略模式表
   - 环境安装
   - 常用命令
   - 项目结构
   - 架构示意
   - 覆盖标的
   - 免责声明
3. 已将 README 提交到 `dev` 分支。
4. 已将 `dev` 分支 push 到远程 GitHub。

相关提交：

```bash
ba92932 Add GitHub README with project overview and usage guide.
```

远程仓库：

```bash
github.com:rd-zhang/my_panic_strategy.git
```

## 新对话启动步骤

新对话中的 AI 应先执行以下命令了解当前状态：

```bash
cd my_panic_strategy
git status --short --branch
git log -3 --oneline
```

然后阅读：

```bash
README.md
docs/文件说明.md
src/panic_strategy/strategy_modes.py
environment.yml
```

如果用户要求继续修改 README 或开发功能，应先查看差异：

```bash
git diff
```

如需提交代码，应先确认：

- 当前所在分支是否为 `dev`。
- 工作区是否有用户未提交改动。
- 不要覆盖用户已有修改。

## 常用命令

激活环境：

```bash
conda activate panic_strategy
```

更新数据：

```bash
python scripts/download_data.py
```

生成主要报告：

```bash
python scripts/generate_multi_asset_strategy_modes_report.py
python scripts/generate_multi_asset_execution_checklist.py
python scripts/generate_global_asset_holding_period_heatmap_report.py
```

控制台摘要：

```bash
PYTHONPATH=src python -m panic_strategy.strategy_modes
```

其他报告：

```bash
python scripts/experiments/generate_nasdaq_dual_signal_report.py
python scripts/experiments/generate_nasdaq_portfolio_allocation_report.py
python scripts/experiments/compare_nasdaq_relaxed_entry_rules.py
python scripts/experiments/generate_four_etf_panic_weight_report.py
```

## 后续 TODO

建议后续优先考虑：

1. 检查 `README.md` 是否需要进一步调整。
   - 是否改成英文版或中英双语版。
   - 是否补充截图或报告预览。
   - 是否新增正式 `LICENSE` 文件。
2. 继续完善成交量相关分析。
   - `src/panic_strategy/multi_asset_engine.py` 已读取 `交易量` 并标准化为 `volume`。
   - `scripts/generate_multi_asset_strategy_modes_report.py` 已加入历史成交量概览。
   - 后续可考虑把量能因子接入具体策略，但需要先验证收益/回撤影响。
3. 新增或修改脚本、报告、数据、策略模式后，同步更新：
   - `README.md`
   - `docs/文件说明.md`
   - 本文件 `docs/AI_HANDOFF.md`
4. 改进项目工程化结构。
   - 可考虑增加 `Makefile` 或 CLI 入口。
   - 当前已拆分为 `src/panic_strategy/`、`scripts/`、`docs/`。
5. 增加测试或回测结果校验。
   - 当前项目主要是脚本式回测与报告生成。
   - 如后续策略逻辑复杂化，应补充最小测试集。
6. 优化报告 UI。
   - 当前报告是静态 HTML。
   - 后续可加入更清晰的对比表、参数说明、风险提示。

## 注意事项

- 这是投资策略研究项目，所有公开说明都应保留“不构成投资建议”的免责声明。
- 历史回测结果不代表未来表现。
- CSV 数据使用中文列名，编码为 UTF-8-BOM。
- 报告输出目录是 `report/`。
- `docs/文件说明.md` 中有维护约定：增删改 Python 脚本、报告、数据或策略模式后，请同步更新该文件。
- 提交前必须检查 `git status` 和 `git diff`。
- 除非用户明确要求，不要主动 push。
