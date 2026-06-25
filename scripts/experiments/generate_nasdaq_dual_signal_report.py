#!/usr/bin/env python3
"""Generate interactive HTML report for dual-signal strategy."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.strategy_engine import (
    StrategyResult,
    load_ohlcv_data,
    resample_ohlc,
    run_buy_hold_benchmark,
    run_dual_signal_strategy,
    run_ma200_trend_strategy,
)

OUTPUT_PATH = ROOT / "report" / "experiments" / "nasdaq_dual_signal_report.html"

STRATEGY_COLOR = "#00CC96"
MA200_COLOR = "#19D3F3"
BENCHMARK_COLOR = "#636EFA"
HYBRID_COLOR = "#AB63FA"
VIX_COLOR = "#FF9800"
VIX_BUY_LEVEL = 28
VIX_SELL_LEVEL = 22
BUY_COLOR = "#00C853"
SELL_COLOR = "#FF1744"
INITIAL_CAPITAL = 100_000.0


def _exposure_stats(strategy, total_days: int) -> dict:
    hold_days = sum(t.hold_days for t in strategy.trades)
    trade_comp = 1.0
    for t in strategy.trades:
        trade_comp *= 1.0 + t.return_pct / 100.0
    invested_cagr = (trade_comp ** (365.25 / hold_days) - 1.0) * 100.0 if hold_days > 0 else 0.0
    return {
        "hold_days": hold_days,
        "exposure_pct": hold_days / total_days * 100.0,
        "trade_compound_pct": (trade_comp - 1.0) * 100.0,
        "invested_cagr_pct": invested_cagr,
    }


def _hybrid_equity(bh_equity: pd.Series, dual_equity: pd.Series, w_bh: float) -> pd.Series:
    return w_bh * bh_equity + (1.0 - w_bh) * dual_equity


def _vix_for_ohlc(ohlc: pd.DataFrame, vix_daily: pd.DataFrame) -> pd.Series:
    if "vix_close" in ohlc.columns:
        return ohlc["vix_close"]
    merged = pd.merge(ohlc[["date"]], vix_daily[["date", "vix_close"]], on="date", how="left")
    return merged["vix_close"].ffill()


def _add_vix_threshold_lines(fig, row: int = 1, col: int = 1) -> None:
    """Red/green dashed lines = dual-signal VIX buy/sell thresholds on right axis."""
    fig.add_hline(
        y=VIX_BUY_LEVEL,
        line_dash="dash",
        line_color="red",
        opacity=0.5,
        row=row,
        col=col,
        secondary_y=True,
        annotation_text=f"VIX={VIX_BUY_LEVEL} 买入阈值",
        annotation_position="right",
        annotation_font_size=10,
        annotation_font_color="red",
    )
    fig.add_hline(
        y=VIX_SELL_LEVEL,
        line_dash="dash",
        line_color="green",
        opacity=0.5,
        row=row,
        col=col,
        secondary_y=True,
        annotation_text=f"VIX={VIX_SELL_LEVEL} 卖出阈值",
        annotation_position="right",
        annotation_font_size=10,
        annotation_font_color="green",
    )


def _stats_table_rows(results, extra: dict | None = None) -> str:
    rows = []
    colors = {
        "dual_signal": STRATEGY_COLOR,
        "ma200_trend": MA200_COLOR,
        "buy_hold": BENCHMARK_COLOR,
        "hybrid_70_30": HYBRID_COLOR,
    }
    for r in results:
        s = r.stats
        exp = (extra or {}).get(r.key, {})
        exposure = f"{exp.get('exposure_pct', 100.0):.1f}%" if r.key != "buy_hold" else "100%"
        rows.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{colors.get(r.key, '#999')}'></span>{r.name}</td>"
            f"<td>{exposure}</td>"
            f"<td>{s['num_trades']}</td>"
            f"<td>{s['trades_per_year']:.1f}</td>"
            f"<td>{s['win_rate_pct']:.1f}%</td>"
            f"<td>{s['total_return_pct']:.1f}%</td>"
            f"<td>{s['cagr_pct']:.1f}%</td>"
            f"<td>{s['max_drawdown_pct']:.1f}%</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def build_equity_figure(results, df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=("权益曲线 & VIX 指数", "策略回撤 (%)"),
    )

    dates = pd.DatetimeIndex(df["date"])
    vix = df["vix_close"]

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=vix,
            mode="lines",
            name="VIX",
            line=dict(color=VIX_COLOR, width=1.5),
            opacity=0.85,
            hovertemplate="%{x|%Y-%m-%d}<br>VIX: %{y:.2f}<extra>VIX</extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    _add_vix_threshold_lines(fig)

    line_styles = {
        "dual_signal": (STRATEGY_COLOR, 2.5),
        "ma200_trend": (MA200_COLOR, 2.0),
        "buy_hold": (BENCHMARK_COLOR, 1.5),
        "hybrid_70_30": (HYBRID_COLOR, 2.0),
    }
    for r in results:
        color, width = line_styles.get(r.key, ("#999", 1.5))
        normalized = r.equity / r.equity.iloc[0] * 100_000
        fig.add_trace(
            go.Scatter(
                x=normalized.index,
                y=normalized.values,
                mode="lines",
                name=r.name,
                line=dict(color=color, width=width),
                hovertemplate="%{x|%Y-%m-%d}<br>权益: $%{y:,.0f}<extra>" + r.name + "</extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

        if r.key == "dual_signal":
            dd = (normalized / normalized.cummax() - 1.0) * 100.0
            fig.add_trace(
                go.Scatter(
                    x=dd.index,
                    y=dd.values,
                    mode="lines",
                    name=f"{r.name} 回撤",
                    line=dict(color=color, width=2),
                    fill="tozeroy",
                    fillcolor="rgba(0,204,150,0.12)",
                    hovertemplate="%{x|%Y-%m-%d}<br>回撤: %{y:.2f}%<extra>" + r.name + "</extra>",
                ),
                row=2,
                col=1,
            )

    fig.update_layout(
        height=760,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=60, t=80, b=40),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="权益 ($)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="VIX", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
    return fig


def build_kline_figure(
    ohlc: pd.DataFrame,
    vix_daily: pd.DataFrame,
    strategies: list[StrategyResult],
    title: str,
) -> go.Figure:
    vix = _vix_for_ohlc(ohlc, vix_daily)
    marker_strategies = [s for s in strategies if s.key in ("dual_signal", "ma200_trend")]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(f"{title} — NASDAQ100 · 200日均线 · VIX", "策略单笔交易收益 (%)"),
    )

    fig.add_trace(
        go.Candlestick(
            x=ohlc["date"],
            open=ohlc["open"],
            high=ohlc["high"],
            low=ohlc["low"],
            close=ohlc["close"],
            name="NASDAQ100",
            increasing_line_color="#EF5350",
            decreasing_line_color="#26A69A",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    if "ma200" in ohlc.columns and ohlc["ma200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=ohlc["date"],
                y=ohlc["ma200"],
                mode="lines",
                name="200日均线",
                line=dict(color=MA200_COLOR, width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>MA200: %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(
            x=ohlc["date"],
            y=vix,
            mode="lines",
            name="VIX",
            line=dict(color=VIX_COLOR, width=1.8),
            opacity=0.9,
            hovertemplate="%{x|%Y-%m-%d}<br>VIX: %{y:.2f}<extra>VIX</extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    _add_vix_threshold_lines(fig)

    buttons = []
    trace_idx = 0  # candlestick=0, ma200=1?, vix=?, then per strategy 3 traces

    # Count base traces: candlestick + optional ma200 + vix
    base_count = 2 + (1 if "ma200" in ohlc.columns and ohlc["ma200"].notna().any() else 0)

    for si, strat in enumerate(marker_strategies):
        show = si == 0
        buy_dates = [t.entry_date for t in strat.trades]
        buy_prices = [t.entry_price for t in strat.trades]
        sell_dates = [t.exit_date for t in strat.trades]
        sell_prices = [t.exit_price for t in strat.trades]
        color = STRATEGY_COLOR if strat.key == "dual_signal" else MA200_COLOR

        fig.add_trace(
            go.Scatter(
                x=buy_dates,
                y=buy_prices,
                mode="markers",
                name=f"{strat.name} 买入",
                marker=dict(symbol="triangle-up", size=13, color=BUY_COLOR, line=dict(width=1.5, color="#fff")),
                visible=show,
                hovertemplate="买入 %{x|%Y-%m-%d}<br>价格: %{y:,.2f}<extra>" + strat.name + "</extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=sell_dates,
                y=sell_prices,
                mode="markers",
                name=f"{strat.name} 卖出",
                marker=dict(symbol="triangle-down", size=13, color=SELL_COLOR, line=dict(width=1.5, color="#fff")),
                visible=show,
                hovertemplate="卖出 %{x|%Y-%m-%d}<br>价格: %{y:,.2f}<extra>" + strat.name + "</extra>",
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

        trade_labels = [
            f"{t.entry_date.date()} → {t.exit_date.date()} | {t.return_pct:+.2f}%"
            for t in strat.trades
        ]
        fig.add_trace(
            go.Scatter(
                x=[t.exit_date for t in strat.trades],
                y=[t.return_pct for t in strat.trades],
                mode="markers+text" if len(strat.trades) <= 25 else "markers",
                text=[f"{t.return_pct:+.1f}%" for t in strat.trades] if len(strat.trades) <= 25 else None,
                textposition="top center",
                name=f"{strat.name} 收益",
                marker=dict(size=9, color=color),
                visible=show,
                hovertext=trade_labels,
                hovertemplate="%{hovertext}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        n_marker_traces = len(marker_strategies) * 3
        vis = [True] * base_count
        for j, s in enumerate(marker_strategies):
            vis.extend([s.key == strat.key] * 3)

        buttons.append(
            dict(
                label=strat.name,
                method="update",
                args=[{"visible": vis}, {"title": f"{title} — {strat.name}"}],
            )
        )

    fig.update_layout(
        height=820,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        margin=dict(l=60, r=100, t=80, b=40),
        hovermode="x unified",
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.16,
                yanchor="top",
                bgcolor="white",
                bordercolor="#ccc",
            )
        ],
        annotations=[
            dict(
                text="买卖点策略:",
                x=0.0,
                y=1.22,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=12),
            )
        ],
    )
    fig.update_yaxes(title_text="NASDAQ100 价格", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="VIX", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="收益 (%)", row=2, col=1)
    return fig


def build_html_report(
    results,
    strategies_for_kline: list[StrategyResult],
    df: pd.DataFrame,
    exposure: dict,
    hybrid: dict,
    ma200_exposure: dict,
) -> str:
    equity_fig = build_equity_figure(results, df)
    equity_html = equity_fig.to_html(full_html=False, include_plotlyjs=False, div_id="equity-chart")

    kline_configs = [
        ("日K", df),
        ("周K", resample_ohlc(df, "W-FRI")),
        ("月K", resample_ohlc(df, "ME")),
    ]

    kline_sections = []
    for i, (label, ohlc) in enumerate(kline_configs):
        fig = build_kline_figure(ohlc, df, strategies_for_kline, label)
        kline_sections.append(
            f'<section class="card"><h2>{label}线</h2>'
            + fig.to_html(full_html=False, include_plotlyjs=False, div_id=f"kline-{i}")
            + "</section>"
        )

    date_start = df["date"].iloc[0].date()
    date_end = df["date"].iloc[-1].date()
    dual_stats = next(r.stats for r in results if r.key == "dual_signal")
    bh_stats = next(r.stats for r in results if r.key == "buy_hold")
    table_extra = {
        "dual_signal": exposure,
        "ma200_trend": ma200_exposure,
        "hybrid_70_30": {"exposure_pct": 70.0 + exposure["exposure_pct"] * 0.3},
    }
    stats_rows = _stats_table_rows(results, table_extra)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>双信号确认策略回测报告</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f4f6f9; --card: #fff; --text: #1a1a2e; --muted: #666; --accent: #2563eb;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
      background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.6;
    }}
    h1 {{ margin: 0 0 8px; font-size: 1.8rem; }}
    h2 {{ margin: 0 0 16px; font-size: 1.25rem; color: var(--accent); }}
    .subtitle {{ color: var(--muted); margin-bottom: 24px; }}
    .card {{
      background: var(--card); border-radius: 12px; padding: 20px 24px;
      margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #eee; }}
    th {{ background: #f8fafc; font-weight: 600; }}
    tr:hover td {{ background: #fafbff; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
    .legend-box {{
      display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px;
      font-size: 0.85rem; color: var(--muted);
    }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; }}
    .tri-up {{ color: {BUY_COLOR}; }}
    .tri-down {{ color: {SELL_COLOR}; }}
    .vix-line {{ color: {VIX_COLOR}; font-weight: 600; }}
    .rule-box {{
      background: #f8fafc; border-left: 4px solid {STRATEGY_COLOR};
      padding: 12px 16px; border-radius: 0 8px 8px 0; margin-top: 12px;
    }}
  </style>
</head>
<body>
  <h1>NASDAQ100 策略回测 · 双信号 &amp; 200日均线趋势</h1>
  <p class="subtitle">数据区间: {date_start} ~ {date_end} | 左轴价格 · 右轴橙色线为 VIX</p>

  <section class="card">
    <h2>图例说明</h2>
    <div class="rule-box" style="border-color:{VIX_COLOR}">
      <p><b>右轴 VIX 曲线（橙色）</b>：CBOE 波动率指数，衡量市场恐慌程度，数值越高越恐慌。</p>
      <p><b style="color:red">红色虚线 VIX = {VIX_BUY_LEVEL}</b>：双信号确认的<b>买入阈值</b>。VIX 升破此线且满足大跌等条件时，触发恐慌抄底买入。</p>
      <p><b style="color:green">绿色虚线 VIX = {VIX_SELL_LEVEL}</b>：双信号确认的<b>卖出阈值</b>。持仓期间 VIX 回落到此线以下（且已满足最短持有期）时，触发卖出。</p>
      <p><b style="color:{MA200_COLOR}">青色点线</b>：200 日移动平均线，200日均线趋势策略的持仓分界线（上方持有、下方空仓）。</p>
    </div>
    <div class="legend-box">
      <span class="legend-item"><span class="tri-up">▲</span> 买入</span>
      <span class="legend-item"><span class="tri-down">▼</span> 卖出</span>
      <span class="legend-item"><span class="vix-line">—</span> VIX（右轴）</span>
      <span class="legend-item">K 线图下拉框可切换「双信号确认 / 200日均线趋势」买卖点</span>
    </div>
  </section>

  <section class="card">
    <h2>策略规则</h2>
    <div class="rule-box">
      <p><b>双信号确认 · 买入</b>：日跌 ≤ -2% · VIX ≥ {VIX_BUY_LEVEL} · 20日回撤 ≥ 6% · 价格 ≥ 200日均线 × 92%</p>
      <p><b>双信号确认 · 卖出</b>：持有 ≥ 10 天 且 VIX ≤ {VIX_SELL_LEVEL}；或持有满 120 天强制卖出 · 冷却 45 天</p>
    </div>
    <div class="rule-box" style="border-color:{MA200_COLOR};margin-top:12px">
      <p><b>200日均线趋势</b>：收盘价 &gt; 200 日均线 → 满仓持有；收盘价 ≤ 200 日均线 → 空仓（现金）</p>
    </div>
  </section>

  <section class="card">
    <h2>为什么总收益差这么多？</h2>
    <div class="rule-box" style="border-color:#636EFA">
      <p>这不是策略「算错了」，而是<b>两种完全不同的仓位逻辑</b>：</p>
      <ul>
        <li><b>买入持有</b>：100% 时间满仓 NASDAQ，完整吃到了 2016–2026 牛市（+{bh_stats['total_return_pct']:.0f}%）。</li>
        <li><b>双信号确认</b>：仅在恐慌日买入，10 年只有 <b>{exposure['hold_days']} 天在场（{exposure['exposure_pct']:.1f}%）</b>，其余 93% 时间现金零收益，自然错过绝大部分涨幅。</li>
        <li>6 笔交易本身全部盈利，连乘收益 <b>+{exposure['trade_compound_pct']:.1f}%</b>；若只按在场时间年化，约 <b>{exposure['invested_cagr_pct']:.0f}%/年</b>——说明「抄底」有效，但<b>大部分钱没在市场里</b>。</li>
      </ul>
      <p>结论：双信号是<b>低仓位、低频率的战术策略</b>，不是替代买入持有的「主仓位」。若既要控回撤又要较高收益，可考虑<b>核心仓买入持有 + 战术仓双信号</b>（见下表混合方案）。</p>
    </div>
  </section>

  <section class="card">
    <h2>绩效对比</h2>
    <table>
      <thead>
        <tr>
          <th>策略</th><th>市场暴露</th><th>交易次数</th><th>次/年</th>
          <th>胜率</th><th>总收益</th><th>年化</th><th>最大回撤</th>
        </tr>
      </thead>
      <tbody>
        {stats_rows}
      </tbody>
    </table>
    <p style="color:var(--muted);font-size:0.85rem;margin:12px 0 0;">
      混合方案（70% 买入持有 + 30% 双信号）：总收益 {hybrid['total_return_pct']:.1f}%，
      年化 {hybrid['cagr_pct']:.1f}%，回撤 {hybrid['max_drawdown_pct']:.1f}%——
      在收益与回撤之间折中。
    </p>
  </section>

  <section class="card">
    <h2>权益曲线 &amp; VIX</h2>
    {equity_html}
  </section>

  {"".join(kline_sections)}
</body>
</html>
"""
    return html


def main() -> None:
    print("加载数据...")
    df = load_ohlcv_data()
    print(f"  {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}, {len(df)} 个交易日")

    print("运行策略回测...")
    dual = run_dual_signal_strategy(df)
    ma200 = run_ma200_trend_strategy(df)
    benchmark = run_buy_hold_benchmark(df)
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    exposure = _exposure_stats(dual, len(df))
    ma200_exposure = _exposure_stats(ma200, len(df))

    hybrid_eq = _hybrid_equity(benchmark.equity, dual.equity, 0.7)
    hybrid_ret = hybrid_eq.iloc[-1] / INITIAL_CAPITAL - 1.0
    hybrid_stats = {
        "total_return_pct": hybrid_ret * 100.0,
        "cagr_pct": ((hybrid_eq.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0,
        "max_drawdown_pct": (hybrid_eq / hybrid_eq.cummax() - 1.0).min() * 100.0,
        "num_trades": dual.stats["num_trades"],
        "trades_per_year": dual.stats["trades_per_year"],
        "win_rate_pct": dual.stats["win_rate_pct"],
    }

    hybrid_result = StrategyResult(
        key="hybrid_70_30",
        name="70%持有+30%双信号",
        description="核心仓长期持有，战术仓恐慌抄底",
        trades=dual.trades,
        equity=hybrid_eq,
        stats=hybrid_stats,
    )
    results = [dual, ma200, benchmark, hybrid_result]
    kline_strategies = [dual, ma200]

    for r in results:
        s = r.stats
        print(
            f"  {r.name}: {s['num_trades']}笔, "
            f"{s['trades_per_year']:.1f}次/年, "
            f"年化{s['cagr_pct']:.1f}%, "
            f"回撤{s['max_drawdown_pct']:.1f}%"
        )
    print(
        f"  双信号持仓占比: {exposure['exposure_pct']:.1f}% | "
        f"交易连乘收益: {exposure['trade_compound_pct']:.1f}%"
    )

    print("生成 HTML 报告...")
    html = build_html_report(results, kline_strategies, df, exposure, hybrid_stats, ma200_exposure)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"报告已保存: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
