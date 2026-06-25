#!/usr/bin/env python3
"""HTML report: multi-asset panic strategy (NASDAQ, SP500, CSI300, STAR50)."""

from __future__ import annotations

from pathlib import Path
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.multi_asset_engine import (
    ASSET_FILES,
    ASSET_NAMES,
    BH_WEIGHT,
    INITIAL_CAPITAL,
    OPTIMAL_WEIGHTS,
    ashare_tactical_config,
    backtest_multi,
    buy_hold_multi,
    load_asset,
    run_asset_hybrid,
    search_weights,
    us_tactical_config,
)

OUTPUT = ROOT / "report" / "experiments" / "four_etf_panic_weight_report.html"
START = "2020-01-01"


def _weight_table(weights: dict[str, float]) -> str:
    rows = []
    for k in ASSET_FILES:
        w = weights.get(k, 0.0)
        if w <= 0:
            continue
        rows.append(f"<tr><td>{ASSET_NAMES[k]}</td><td>{w*100:.0f}%</td></tr>")
    return (
        "<table><thead><tr><th>资产</th><th>权重</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _asset_stats_table() -> str:
    rows = []
    for key in ASSET_FILES:
        r = run_asset_hybrid(key)
        s = r.stats
        df = load_asset(key)
        years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
        bh_cagr = ((df["close"].iloc[-1] / df["close"].iloc[0]) ** (1 / years) - 1) * 100
        rows.append(
            f"<tr>"
            f"<td>{ASSET_NAMES[key]}</td>"
            f"<td>{s['sleeve_cagr_pct']:.1f}%</td>"
            f"<td>{bh_cagr:.1f}%</td>"
            f"<td>{s['sleeve_max_drawdown_pct']:.1f}%</td>"
            f"<td>{s['tactical_rounds']}</td>"
            f"<td>{s['win_rate_pct']:.0f}%</td>"
            f"<td>{s['trades_per_year']:.1f}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>资产</th><th>混合策略年化</th><th>买入持有年化</th>"
        "<th>最大回撤</th><th>战术轮次</th><th>战术胜率</th><th>交易/年</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _ranked_weights_table(ranked: list) -> str:
    rows = []
    for i, (wts, st, sc) in enumerate(ranked[:8], 1):
        parts = " · ".join(f"{ASSET_NAMES[k]}{v*100:.0f}%" for k, v in wts.items() if v > 0)
        calmar = st["cagr_pct"] / abs(st["max_drawdown_pct"]) if st["max_drawdown_pct"] < 0 else 0
        style = " style='background:#ecfdf5'" if i == 1 else ""
        rows.append(
            f"<tr{style}><td>{i}</td><td>{parts}</td>"
            f"<td>{st['cagr_pct']:.1f}%</td><td>{st['max_drawdown_pct']:.1f}%</td>"
            f"<td>{calmar:.2f}</td><td>{sc:.1f}</td></tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>#</th><th>权重</th><th>年化</th><th>回撤</th><th>Calmar</th><th>得分</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _fig_portfolio(multi, bh_equity) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.08,
        subplot_titles=("多资产组合权益 ($100k)", "相对峰值回撤 (%)"),
    )
    fig.add_trace(
        go.Scatter(
            x=multi.equity_total.index,
            y=multi.equity_total.values,
            name="混合 panic 策略",
            line=dict(color="#636EFA", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bh_equity.index,
            y=bh_equity.values,
            name="同权重买入持有",
            line=dict(color="#AB63FA", width=2, dash="dot"),
        ),
        row=1,
        col=1,
    )
    dd = (multi.equity_total / multi.equity_total.cummax() - 1) * 100
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            name="策略回撤",
            fill="tozeroy",
            line=dict(color="#EF553B", width=1),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(height=650, template="plotly_white", hovermode="x unified")
    fig.update_yaxes(title_text="权益 ($)", row=1, col=1)
    fig.update_yaxes(title_text="回撤 %", row=2, col=1)
    return fig


def _fig_assets(multi) -> go.Figure:
    fig = go.Figure()
    colors = {"nasdaq": "#636EFA", "sp500": "#00CC96", "csi300": "#EF553B", "star50": "#FFA15A"}
    for key, r in multi.asset_results.items():
        w = multi.weights[key]
        scaled = r.equity_total * w
        fig.add_trace(
            go.Scatter(
                x=scaled.index,
                y=scaled.values,
                name=f"{ASSET_NAMES[key]} ({w*100:.0f}%)",
                line=dict(color=colors.get(key, "#333"), width=1.5),
            )
        )
    fig.update_layout(
        height=400,
        template="plotly_white",
        title="各资产 sleeve 贡献 (加权)",
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="权益 ($)")
    return fig


def build_html(multi, bh_stats, bh_equity, ranked) -> str:
    s = multi.stats
    us_cfg = us_tactical_config()
    ash_cfg = ashare_tactical_config()
    chart1 = _fig_portfolio(multi, bh_equity).to_html(
        full_html=False, include_plotlyjs=False, div_id="portfolio-chart"
    )
    chart2 = _fig_assets(multi).to_html(full_html=False, include_plotlyjs=False, div_id="asset-chart")

    strat_calmar = s["cagr_pct"] / abs(s["max_drawdown_pct"]) if s["max_drawdown_pct"] < 0 else 0
    bh_calmar = (
        bh_stats["cagr_pct"] / abs(bh_stats["max_drawdown_pct"])
        if bh_stats["max_drawdown_pct"] < 0
        else 0
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>多资产恐慌抄底策略报告</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{color:#2563eb;margin-top:0}}
table{{width:100%;border-collapse:collapse;font-size:.9rem}}
th,td{{padding:8px 12px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.rule{{background:#f8fafc;border-left:4px solid #636EFA;padding:12px 16px;margin:12px 0}}
.num{{font-size:1.4rem;font-weight:700;color:#636EFA}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:16px}}
.item{{background:#f8fafc;padding:12px;border-radius:8px}}
.note{{color:#666;font-size:.85rem}}
</style>
</head>
<body>
<h1>多资产恐慌抄底策略</h1>
<p>NASDAQ100 · 标普500 · 沪深300 · 科创50 · 回测区间 {START} 起 · 初始资金 ${INITIAL_CAPITAL:,.0f}</p>

<div class="card">
<h2>推荐组合（权重搜索最优）</h2>
<div class="grid">
  <div class="item"><div>策略年化</div><div class="num">{s['cagr_pct']:.1f}%</div></div>
  <div class="item"><div>买入持有年化</div><div class="num">{bh_stats['cagr_pct']:.1f}%</div></div>
  <div class="item"><div>策略最大回撤</div><div class="num">{s['max_drawdown_pct']:.1f}%</div></div>
  <div class="item"><div>买入持有回撤</div><div class="num">{bh_stats['max_drawdown_pct']:.1f}%</div></div>
  <div class="item"><div>Calmar (策略/BH)</div><div class="num">{strat_calmar:.2f} / {bh_calmar:.2f}</div></div>
  <div class="item"><div>总收益</div><div class="num">{s['total_return_pct']:.0f}%</div></div>
</div>
<p class="note">权重约束：至少 2 种资产 · 单资产 ≤ 45% · 最大回撤 &gt; -35%</p>
{_weight_table(multi.weights)}
</div>

<div class="card">
<h2>单资产 sleeve（各 {BH_WEIGHT*100:.0f}% 底仓 + {(1-BH_WEIGHT)*100:.0f}% panic 战术）</h2>
<p class="note">美股用真实 VIX；A 股无 VIX，用 20 日实现波动率 &gt; 历史中位数×1.15 作为恐慌代理。</p>
{_asset_stats_table()}
</div>

<div class="card">
<h2>执行规则摘要</h2>
<div class="rule">
<p><b>美股（NASDAQ / 标普500）</b></p>
<ul>
<li>底仓 {BH_WEIGHT*100:.0f}% 买入持有；战术层 {(1-BH_WEIGHT)*100:.0f}% 运行 core(MA200) + 战术 + 储备 DCA</li>
<li>战术买入：2 日内 VIX≥{us_cfg.vix_buy:.0f} 且日跌≤{us_cfg.nasdaq_drop_pct:.1f}%；20 日回撤≥{abs(us_cfg.drawdown_20_min):.0f}%</li>
<li>战术卖出：持有≥10 天且 VIX≤{us_cfg.vix_sell:.0f}，或满 120 天</li>
</ul>
<p><b>A 股（沪深300 / 科创50）</b></p>
<ul>
<li>同样 {BH_WEIGHT*100:.0f}/{(1-BH_WEIGHT)*100:.0f} 结构；恐慌代理 = 高波动日 + 大跌日（2 日窗口双确认）</li>
<li>战术买入：日跌≤{ash_cfg.nasdaq_drop_pct:.1f}%；20 日回撤≥{abs(ash_cfg.drawdown_20_min):.0f}%</li>
<li>战术卖出：波动回落（代理 VIX≤{ash_cfg.vix_sell:.0f}）或满 {ash_cfg.tactical_max_hold} 天</li>
</ul>
</div>
</div>

<div class="card">
<h2>权重搜索 Top 8（{START} 起）</h2>
{_ranked_weights_table(ranked)}
</div>

<div class="card">
<h2>组合权益曲线</h2>
{chart1}
</div>

<div class="card">
<h2>各资产贡献</h2>
{chart2}
</div>

<div class="card">
<h2>说明</h2>
<ul>
<li>策略在控制回撤的同时，通过 panic 战术层捕获大跌反弹；纯 panic sleeve 在牛市跑输买入持有，故采用 {BH_WEIGHT*100:.0f}/{(1-BH_WEIGHT)*100:.0f} 混合。</li>
<li>A 股无 VIX 数据，实现波动率仅为近似；沪深300 战术胜率偏低，建议降低 A 股权重或等待更极端恐慌信号。</li>
<li>最优权重偏向美股（NASDAQ+标普 90%），因 2020–2026 美股涨幅显著高于 A 股。</li>
</ul>
</div>
</body>
</html>"""


def main() -> None:
    ranked = search_weights(list(ASSET_FILES.keys()), start=START, step=0.05)
    weights = ranked[0][0] if ranked else OPTIMAL_WEIGHTS
    multi = backtest_multi(weights, start=START)
    bh = buy_hold_multi(weights, START)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(multi, bh, bh["equity"], ranked), encoding="utf-8")

    s = multi.stats
    print(f"报告: {OUTPUT}")
    print(f"权重: " + ", ".join(f"{ASSET_NAMES[k]}{v*100:.0f}%" for k, v in weights.items() if v > 0))
    print(
        f"策略 年化{s['cagr_pct']:.1f}% 回撤{s['max_drawdown_pct']:.1f}% | "
        f"BH 年化{bh['cagr_pct']:.1f}% 回撤{bh['max_drawdown_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
