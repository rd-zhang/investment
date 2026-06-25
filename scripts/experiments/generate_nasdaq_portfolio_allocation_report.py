#!/usr/bin/env python3
"""HTML report for NASDAQ portfolio position management & drawdown DCA."""

from __future__ import annotations

from pathlib import Path
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.portfolio_strategy import (
    backtest_portfolio,
    recommended_config,
)
from panic_strategy.strategy_engine import load_ohlcv_data, run_buy_hold_benchmark

OUTPUT = ROOT / "report" / "experiments" / "nasdaq_portfolio_allocation_report.html"
INITIAL = 100_000.0


def _hybrid_blend_table(df, bh, portfolio_result) -> str:
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    rows = []
    best_calmar = -1.0
    best_w = 0.7

    for w in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        equity = w * bh.equity + (1.0 - w) * portfolio_result.equity_total
        total_ret = (equity.iloc[-1] / INITIAL - 1.0) * 100.0
        cagr = ((equity.iloc[-1] / INITIAL) ** (1.0 / years) - 1.0) * 100.0
        dd = (equity / equity.cummax() - 1.0).min() * 100.0
        calmar = cagr / abs(dd) if dd < 0 else 0.0
        if calmar > best_calmar:
            best_calmar = calmar
            best_w = w
        tags = []
        if w == 0.7:
            tags.append("旧默认")
        if w == best_w:
            tags.append("Calmar最高")
        label = f"持有 {w*100:.0f}% + 策略 {100-w*100:.0f}%"
        if tags:
            label += f" ({', '.join(tags)})"
        style = " style='background:#ecfdf5'" if w == best_w else (
            " style='background:#fffbeb'" if w == 0.7 and best_w != 0.7 else ""
        )
        rows.append(
            f"<tr{style}>"
            f"<td>{label}</td>"
            f"<td>{total_ret:.1f}%</td>"
            f"<td>{cagr:.1f}%</td>"
            f"<td>{dd:.1f}%</td>"
            f"<td>{calmar:.2f}</td>"
            f"</tr>"
        )

    note = (
        f"Calmar 最高为 <b>持有 {best_w*100:.0f}% + 策略 {100-best_w*100:.0f}%</b>（{best_calmar:.2f}）。"
        "偏收益选 80/20 或 90/10，偏控回撤选 50/50 或 60/40。"
    )
    return (
        "<table><thead><tr>"
        "<th>混合比例</th><th>10年总收益</th><th>年化</th><th>最大回撤</th><th>Calmar</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + f"</tbody></table><p style='color:#666;font-size:.85rem'>{note}</p>"
    )


def _fig_equity(result, bh) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.08,
        subplot_titles=("总组合 vs NASDAQ sleeve vs 买入持有(40%资金)", "NASDAQ 暴露 (% 占总资金)"),
    )
    cfg = result.config
    bh_scaled = bh.equity / bh.equity.iloc[0] * INITIAL * cfg.nasdaq_weight

    for series, name, color, row in [
        (result.equity_total, "总组合 (含60%空闲)", "#636EFA", 1),
        (result.equity_sleeve, f"NASDAQ sleeve ({cfg.nasdaq_weight*100:.0f}%)", "#00CC96", 1),
        (bh_scaled, f"买入持有×{cfg.nasdaq_weight*100:.0f}%", "#AB63FA", 1),
        (result.nasdaq_exposure_pct, "实际股票暴露", "#FF9800", 2),
    ]:
        fig.add_trace(
            go.Scatter(x=series.index, y=series.values, name=name, line=dict(color=color, width=2)),
            row=row,
            col=1,
        )

    fig.update_layout(height=700, template="plotly_white", hovermode="x unified")
    fig.update_yaxes(title_text="权益 ($)", row=1, col=1)
    fig.update_yaxes(title_text="暴露 %", row=2, col=1)
    return fig


def _dca_table(events: list[dict]) -> str:
    if not events:
        return "<p>回测期内未触发补仓。</p>"
    rows = []
    for e in events:
        rows.append(
            f"<tr><td>{e['date']}</td><td>第{e['tier']}档</td>"
            f"<td>{e['drawdown_pct']:.1f}%</td><td>{e['vix']}</td>"
            f"<td>${e['amount']:,.0f}</td><td>{e['price']:,.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>日期</th><th>档位</th><th>sleeve回撤</th>"
        "<th>VIX</th><th>买入金额</th><th>价格</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def build_html(result, bh, df) -> str:
    s = result.stats
    c = result.config
    fig = _fig_equity(result, bh)
    chart = fig.to_html(full_html=False, include_plotlyjs=False, div_id="portfolio-chart")
    hybrid_table = _hybrid_blend_table(df, bh, result)

    tier_rows = ""
    for i, t in enumerate(c.drawdown_tiers, 1):
        vix_note = f"VIX≥{t.min_vix:.0f}" if t.min_vix > 0 else "无VIX要求"
        tier_rows += (
            f"<tr><td>第{i}档</td><td>sleeve 回撤 ≤ {t.drawdown_pct:.0f}%</td>"
            f"<td>{vix_note}</td><td>动用初始储备的 {t.deploy_reserve_pct*100:.0f}%</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>NASDAQ 仓位管理与补仓方案</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{color:#2563eb;margin-top:0}}
table{{width:100%;border-collapse:collapse;font-size:.9rem}}
th,td{{padding:8px 12px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.rule{{background:#f8fafc;border-left:4px solid #00CC96;padding:12px 16px;margin:12px 0}}
.num{{font-size:1.4rem;font-weight:700;color:#00CC96}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}}
.item{{background:#f8fafc;padding:12px;border-radius:8px}}
</style>
</head>
<body>
<h1>NASDAQ100 仓位管理 & 回撤补仓方案</h1>
<p>假设总资金 ${c.total_capital:,.0f} · 仅 {c.nasdaq_weight*100:.0f}% 配置 NASDAQ · 其余 {s['idle_capital_pct']:.0f}% 空闲（可投标普500/沪深300/黄金等）</p>

<div class="card">
<h2>推荐参数（2016–2026 回测优化）</h2>
<div class="grid">
  <div class="item"><div>NASDAQ sleeve 年化</div><div class="num">{s['sleeve_cagr_pct']:.1f}%</div></div>
  <div class="item"><div>sleeve 10年收益</div><div class="num">{s['sleeve_return_pct']:.0f}%</div></div>
  <div class="item"><div>sleeve 最大回撤</div><div class="num">{s['sleeve_max_drawdown_pct']:.1f}%</div></div>
  <div class="item"><div>总组合年化</div><div class="num">{s['cagr_pct']:.1f}%</div></div>
  <div class="item"><div>年交易频率</div><div class="num">{s['trades_per_year']:.1f} 次</div></div>
  <div class="item"><div>平均股票暴露</div><div class="num">{s['avg_nasdaq_exposure_pct']:.0f}%</div></div>
</div>
</div>

<div class="card">
<h2>资金分层（以 $100,000 为例）</h2>
<div class="rule">
<p><b>第1层 · 总资金 100%</b></p>
<ul>
<li><b>{c.nasdaq_weight*100:.0f}% → NASDAQ sleeve</b>（${INITIAL*c.nasdaq_weight:,.0f}）专用于本策略</li>
<li><b>{s['idle_capital_pct']:.0f}% → 空闲</b>（${INITIAL*(1-c.nasdaq_weight):,.0f}）留给标普500、沪深300、科创50、黄金、猪周期、石油电力等</li>
</ul>
<p><b>第2层 · NASDAQ sleeve 内部再分三仓</b></p>
<ul>
<li><b>核心仓 {c.core_weight*100:.0f}%</b>（${INITIAL*c.nasdaq_weight*c.core_weight:,.0f}）— 200日均线上方满仓此部分，跌破均线清仓</li>
<li><b>战术仓 {c.tactical_weight*100:.0f}%</b>（${INITIAL*c.nasdaq_weight*c.tactical_weight:,.0f}）— 双信号恐慌抄底，VIX 回落后卖出</li>
<li><b>补仓储备 {c.reserve_weight*100:.0f}%</b>（${INITIAL*c.nasdaq_weight*c.reserve_weight:,.0f}）— 平时现金不动，仅在 sleeve 回撤时分档买入</li>
</ul>
</div>
</div>

<div class="card">
<h2>三条执行规则</h2>
<div class="rule">
<p><b>规则 A · 核心仓（200日均线，约 1–2 次/年）</b><br/>
收盘价 &gt; 200日均线 → 用核心仓预算买入；收盘价 ≤ 200日均线 → 卖出核心仓 + 已补仓筹码，空仓等待。</p>
<p><b>规则 B · 战术仓（综合放宽 + ②+⑥，约 1.2 次/年）</b><br/>
买入：2日内 VIX≥{c.vix_buy:.0f} 与日跌≤{c.nasdaq_drop_pct:.1f}%；20日回撤≥{abs(c.drawdown_20_min):.0f}%；<b>跌破 MA200 也允许</b><br/>
卖出：持有≥10天 且 VIX≤{c.vix_sell:.0f}，或持有满120天；卖出后冷却45天。</p>
<p><b>规则 C · 回撤补仓（分3档，约 0.3 次/年）</b><br/>
监控 NASDAQ sleeve 相对其历史峰值的回撤，分档动用「补仓储备」：</p>
<table>
<thead><tr><th>档位</th><th>触发条件</th><th>附加</th><th>动作</th></tr></thead>
<tbody>{tier_rows}</tbody>
</table>
<p>每档仅触发一次；sleeve 创新高后档位重置。两档补仓间隔 ≥ {c.dca_cooldown_days} 天。</p>
</div>
</div>

<div class="card">
<h2>持有 × 策略 混合比例对比（全 $100,000）</h2>
<p>若 NASDAQ 部分采用「一部分买入持有 + 一部分本组合策略」时的历史表现（2016–2026）：</p>
{hybrid_table}
</div>

<div class="card">
<h2>回测补仓记录</h2>
{_dca_table(result.dca_events)}
</div>

<div class="card">
<h2>权益曲线</h2>
{chart}
<p style="color:#666;font-size:.85rem">说明：总组合收益含 60% 空闲现金（计 0 收益）。NASDAQ sleeve 才是本策略真实表现。</p>
</div>

<div class="card">
<h2>后续扩展</h2>
<p>你提供标普500、沪深300、科创50、黄金等数据后，可将「空闲 60%」按各资产 sleeve 独立运行同一套框架，汇总为总组合报告。</p>
</div>
</body>
</html>"""


def main() -> None:
    df = load_ohlcv_data()
    cfg = recommended_config()
    result = backtest_portfolio(df, cfg)
    bh = run_buy_hold_benchmark(df)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(result, bh, df), encoding="utf-8")
    s = result.stats
    print(f"报告: {OUTPUT}")
    print(
        f"战术规则: VIX≥{cfg.vix_buy:.0f} 跌{cfg.nasdaq_drop_pct}% 回撤{cfg.drawdown_20_min}% | "
        f"②+⑥"
    )
    print(
        f"NASDAQ {cfg.nasdaq_weight*100:.0f}% | sleeve年化 {s['sleeve_cagr_pct']:.1f}% | "
        f"总年化 {s['cagr_pct']:.1f}% | 战术胜率 {s['win_rate_pct']:.0f}%"
    )


if __name__ == "__main__":
    main()
