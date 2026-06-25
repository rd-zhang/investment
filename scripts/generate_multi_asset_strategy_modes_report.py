#!/usr/bin/env python3
"""HTML report: per-asset assigned strategy + all-mode comparison."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.strategy_modes import (
    ASSET_SPECS,
    INITIAL_CAPITAL,
    MODE_BUY_HOLD,
    MODE_CYCLE_BOTTOM,
    MODE_GRID,
    MODE_NAMES,
    MODE_PANIC,
    MODE_VALUATION,
    best_mode,
    load_spec,
    run_all_modes,
)

OUTPUT = ROOT / "report" / "multi_asset_strategy_modes_report.html"

MODE_COLORS = {
    MODE_BUY_HOLD: "#AB63FA",
    MODE_PANIC: "#636EFA",
    MODE_VALUATION: "#00CC96",
    MODE_GRID: "#FFA15A",
    MODE_CYCLE_BOTTOM: "#19D3F3",
}

ACTIVE_MODES = (MODE_PANIC, MODE_VALUATION, MODE_GRID, MODE_CYCLE_BOTTOM)


def _format_volume(value: float) -> str:
    if pd.isna(value):
        return "-"
    abs_value = abs(value)
    if abs_value >= 100_000_000:
        return f"{value / 100_000_000:.2f}亿"
    if abs_value >= 10_000:
        return f"{value / 10_000:.1f}万"
    return f"{value:,.0f}"


def _volume_stats(spec) -> dict:
    df = load_spec(spec)
    if "volume" not in df.columns:
        return {}
    vol = df.set_index("date")["volume"].dropna()
    if vol.empty:
        return {}
    avg20 = vol.rolling(20, min_periods=5).mean().iloc[-1]
    avg252 = vol.rolling(252, min_periods=60).mean().iloc[-1]
    ratio = avg20 / avg252 if pd.notna(avg252) and avg252 > 0 else float("nan")
    return {
        "start": vol.index[0],
        "end": vol.index[-1],
        "latest": vol.iloc[-1],
        "avg20": avg20,
        "avg252": avg252,
        "ratio": ratio,
        "days": len(vol),
    }


def _volume_table() -> str:
    rows = []
    for spec in ASSET_SPECS:
        stats = _volume_stats(spec)
        if not stats:
            continue
        rows.append(
            "<tr>"
            f"<td>{spec.name}</td>"
            f"<td>{stats['start']:%Y-%m-%d} ~ {stats['end']:%Y-%m-%d}</td>"
            f"<td>{stats['days']}</td>"
            f"<td>{_format_volume(stats['latest'])}</td>"
            f"<td>{_format_volume(stats['avg20'])}</td>"
            f"<td>{_format_volume(stats['avg252'])}</td>"
            f"<td>{stats['ratio']:.2f}x</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>资产</th><th>成交量区间</th><th>样本天数</th><th>最新成交量</th>"
        "<th>20日均量</th><th>252日均量</th><th>20日/252日</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _assignment_table(all_results: dict) -> str:
    rows = []
    for spec in ASSET_SPECS:
        res = all_results.get(spec.key)
        if not res:
            continue
        assigned = spec.assigned_mode()
        s = res[assigned].stats
        bh = res[MODE_BUY_HOLD].stats
        bt = best_mode(res, spec)
        match = "✓" if assigned == bt else "≠"
        style = " style='background:#ecfdf5'"
        rows.append(
            f"<tr{style}>"
            f"<td>{spec.name}</td>"
            f"<td>{spec.category}</td>"
            f"<td><b>{MODE_NAMES[assigned]}</b></td>"
            f"<td>{spec.strategy_note}</td>"
            f"<td>{s['cagr_pct']:.1f}%</td>"
            f"<td>{bh['cagr_pct']:.1f}%</td>"
            f"<td>{s['max_drawdown_pct']:.1f}%</td>"
            f"<td>{s['calmar']:.2f}</td>"
            f"<td>{MODE_NAMES[bt][:8]}{match}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>资产</th><th>类型</th><th>指定策略</th><th>理由</th>"
        "<th>年化</th><th>BH</th><th>回撤</th><th>Calmar</th><th>vs回测最优</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _summary_table(all_results: dict) -> str:
    rows = []
    for spec in ASSET_SPECS:
        res = all_results.get(spec.key)
        if not res:
            continue
        bh = res[MODE_BUY_HOLD].stats
        assigned = spec.assigned_mode()
        best = best_mode(res, spec)
        for mode in ACTIVE_MODES:
            if mode not in res:
                continue
            s = res[mode].stats
            tags = []
            if mode == assigned:
                tags.append("指定")
            if mode == best:
                tags.append("回测最优")
            tag = ", ".join(tags)
            style = " style='background:#ecfdf5'" if mode == assigned else ""
            rows.append(
                f"<tr{style}>"
                f"<td>{spec.name}</td>"
                f"<td>{MODE_NAMES[mode]}</td>"
                f"<td>{s['cagr_pct']:.1f}%</td>"
                f"<td>{bh['cagr_pct']:.1f}%</td>"
                f"<td>{s['max_drawdown_pct']:.1f}%</td>"
                f"<td>{s['calmar']:.2f}</td>"
                f"<td>{tag}</td>"
                f"</tr>"
            )
    return (
        "<table><thead><tr>"
        "<th>资产</th><th>策略</th><th>年化</th><th>BH</th><th>回撤</th><th>Calmar</th><th>标记</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _fig_portfolio_assigned(all_results: dict) -> go.Figure:
    parts = []
    for spec in ASSET_SPECS:
        res = all_results.get(spec.key)
        if not res:
            continue
        mode = spec.assigned_mode()
        eq = res[mode].equity
        norm = eq / eq.iloc[0]
        parts.append(norm.rename(spec.name))

    combined = pd.concat(parts, axis=1, sort=True).ffill().bfill()
    avg = combined.mean(axis=1) * INITIAL_CAPITAL
    bh_parts = []
    for spec in ASSET_SPECS:
        res = all_results.get(spec.key)
        if not res:
            continue
        eq = res[MODE_BUY_HOLD].equity
        bh_parts.append((eq / eq.iloc[0]).rename(spec.name))
    bh_avg = pd.concat(bh_parts, axis=1, sort=True).ffill().bfill().mean(axis=1) * INITIAL_CAPITAL

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=avg.index,
            y=avg.values,
            name="等权组合（各用指定策略）",
            line=dict(color="#636EFA", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bh_avg.index,
            y=bh_avg.values,
            name="等权买入持有",
            line=dict(color="#AB63FA", width=2, dash="dot"),
        )
    )
    fig.update_layout(
        height=420,
        template="plotly_white",
        title="全资产等权组合：指定策略 vs 买入持有",
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="权益 ($)")
    return fig


def _fig_asset(spec, results: dict) -> go.Figure:
    assigned = spec.assigned_mode()
    best = best_mode(results, spec)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.06,
        subplot_titles=(
            f"{spec.name} — 指定: {MODE_NAMES[assigned]}",
            "回撤 (%)",
        ),
    )

    chart_modes = [MODE_BUY_HOLD] + [m for m in ACTIVE_MODES if m in results]
    for mode in chart_modes:
        r = results[mode]
        name = MODE_NAMES[mode]
        if mode == assigned:
            name += " ◆指定"
        if mode == best:
            name += " ★最优"
        width = 3.0 if mode == assigned else (2.0 if mode == best else 1.2)
        dash = "dot" if mode == MODE_BUY_HOLD else "solid"
        fig.add_trace(
            go.Scatter(
                x=r.equity.index,
                y=r.equity.values,
                name=name,
                line=dict(color=MODE_COLORS[mode], width=width, dash=dash),
            ),
            row=1,
            col=1,
        )

    active = results[assigned]
    for ev in active.events[:50]:
        ts = pd.Timestamp(ev["date"])
        y_val = active.equity.asof(ts) if not active.equity.empty else None
        if y_val is None or pd.isna(y_val):
            continue
        fig.add_trace(
            go.Scatter(
                x=[ts],
                y=[y_val],
                mode="markers",
                marker=dict(
                    symbol="triangle-up" if ev["type"] == "buy" else "triangle-down",
                    size=7,
                    color="#EF553B" if ev["type"] == "buy" else "#19D3F3",
                ),
                showlegend=False,
            ),
            row=1,
            col=1,
        )

    for mode in [m for m in ACTIVE_MODES if m in results]:
        eq = results[mode].equity
        dd = (eq / eq.cummax() - 1) * 100
        fig.add_trace(
            go.Scatter(
                x=dd.index,
                y=dd.values,
                line=dict(color=MODE_COLORS[mode], width=1 if mode != assigned else 2),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig.update_layout(height=520, template="plotly_white", hovermode="x unified", margin=dict(t=60))
    fig.update_yaxes(title_text="权益 ($)", row=1, col=1)
    fig.update_yaxes(title_text="回撤 %", row=2, col=1)
    return fig


def _recommendation_card(spec, results: dict) -> str:
    assigned = spec.assigned_mode()
    best = best_mode(results, spec)
    sa = results[assigned].stats
    sb = results[best].stats
    lines = [
        f"<b>指定策略</b>：{MODE_NAMES[assigned]} — {spec.strategy_note}",
        f"表现：年化 {sa['cagr_pct']:.1f}%，回撤 {sa['max_drawdown_pct']:.1f}%，"
        f"Calmar {sa['calmar']:.2f}",
    ]
    if best != assigned:
        lines.append(
            f"<span style='color:#666'>回测 Calmar 最高为 {MODE_NAMES[best]} "
            f"({sb['calmar']:.2f})，指定策略偏实战可执行性。</span>"
        )
    return "<p>" + "<br/>".join(lines) + "</p>"


def build_html(all_results: dict) -> str:
    portfolio_chart = _fig_portfolio_assigned(all_results).to_html(
        full_html=False, include_plotlyjs=False, div_id="portfolio-chart"
    )
    index_cards: list[str] = []
    stock_cards: list[str] = []
    for spec in ASSET_SPECS:
        res = all_results.get(spec.key)
        if not res:
            continue
        fig = _fig_asset(spec, res)
        card = (
            f"<div class='card'><h2>{spec.name} ({spec.category})</h2>"
            f"{_recommendation_card(spec, res)}"
            f"{fig.to_html(full_html=False, include_plotlyjs=False, div_id=f'chart-{spec.key}')}"
            f"</div>"
        )
        if spec.category in ("us_index", "ashare_etf"):
            index_cards.append(card)
        else:
            stock_cards.append(card)

    stock_specs = [s for s in ASSET_SPECS if s.category not in ("us_index", "ashare_etf")]
    index_specs = [s for s in ASSET_SPECS if s.category in ("us_index", "ashare_etf")]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>多资产指定策略报告</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{color:#2563eb;margin-top:0;font-size:1.15rem}} h3{{color:#475569;margin:18px 0 8px}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}}
th,td{{padding:7px 10px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.legend{{display:flex;flex-wrap:wrap;gap:16px;font-size:.85rem;margin:12px 0}}
.dot{{width:12px;height:12px;border-radius:2px;display:inline-block}}
.badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:.75rem;margin-right:6px}}
.b-panic{{background:#eef2ff;color:#4338ca}}
.b-val{{background:#ecfdf5;color:#047857}}
.b-grid{{background:#fff7ed;color:#c2410c}}
.b-cycle{{background:#ecfeff;color:#0e7490}}
</style>
</head>
<body>
<h1>多资产指定策略回测报告</h1>
<p>共 {len(ASSET_SPECS)} 个标的 · 指数/ETF {len(index_specs)} · 个股 {len(stock_specs)} · 初始 ${INITIAL_CAPITAL:,.0f}/标的</p>

<div class="card legend">
  <span><span class="badge b-panic">Panic</span>高 Beta / VIX 恐慌</span>
  <span><span class="badge b-val">估值 DCA</span>周期 / 收息 / 大宗</span>
  <span><span class="badge b-grid">网格</span>新消费震荡</span>
  <span><span class="badge b-cycle">周期底</span>平时空仓，深跌手动买</span>
  ◆ 指定策略 · ★ 回测 Calmar 最优
</div>

<div class="card">
<h2>指定策略配置表（核心）</h2>
{_assignment_table(all_results)}
</div>

<div class="card">
<h2>等权组合（每只标的用指定策略）</h2>
{portfolio_chart}
</div>

<div class="card">
<h2>全策略对比明细</h2>
{_summary_table(all_results)}
</div>

<div class="card">
<h2>历史成交量概览</h2>
<p>成交量来自 `historical_data/` 的原始 CSV，已统一解析为数值；该表用于检查近期量能相对历史均量是否放大或萎缩。</p>
{_volume_table()}
</div>

<h3>指数 / ETF</h3>
{"".join(index_cards)}

<h3>个股</h3>
{"".join(stock_cards)}

<div class="card">
<h2>说明</h2>
<ul>
<li>A 股数据：akshare → 东方财富，前复权；异常涨跌幅已过滤。</li>
<li>每只标的仍跑 4 种模式，但<strong>指定策略</strong>列为你应执行的主策略。</li>
<li>组合曲线：所有标的等权，各跑各自指定策略后取平均。</li>
</ul>
</div>
</body>
</html>"""


def main() -> None:
    all_results: dict = {}
    for spec in ASSET_SPECS:
        path = ROOT / "historical_data" / spec.file
        if not path.exists():
            print(f"skip {spec.name}: missing {spec.file}")
            continue
        all_results[spec.key] = run_all_modes(spec)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(all_results), encoding="utf-8")
    print(f"报告: {OUTPUT}")
    print(f"共 {len(all_results)} 个资产")


if __name__ == "__main__":
    main()
