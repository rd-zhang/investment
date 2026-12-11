#!/usr/bin/env python3
"""Verify the claim: "buy S&P 500 when VIX > 35, sell when VIX < 20, ~100% win rate"."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "historical_data"
OUT_DIR = ROOT / "report" / "experiments"

ENTRY_VIX = 35.0
EXIT_VIX = 20.0
CASH_RATE = 0.03  # assumed annual yield on the cash sitting idle between episodes


@dataclass
class Episode:
    entry_date: pd.Timestamp
    entry_spx: float
    exit_date: pd.Timestamp | None = None
    exit_spx: float | None = None
    bars: int = 0
    peak_vix: float = 0.0
    trough_spx: float = 0.0
    buy_prices: list[float] = field(default_factory=list)

    @property
    def open_position(self) -> bool:
        return self.exit_date is None

    @property
    def lump_return_pct(self) -> float:
        return (self.exit_spx / self.entry_spx - 1.0) * 100.0

    @property
    def dca_cost(self) -> float:
        """Average cost of spending the same dollar amount on every buy day."""
        prices = np.array(self.buy_prices)
        return float(len(prices) / np.sum(1.0 / prices))

    @property
    def dca_return_pct(self) -> float:
        return (self.exit_spx / self.dca_cost - 1.0) * 100.0

    @property
    def paper_loss_pct(self) -> float:
        """Deepest mark-to-market loss vs the first buy while holding."""
        return (self.trough_spx / self.entry_spx - 1.0) * 100.0

    @property
    def hold_days(self) -> int:
        return (self.exit_date - self.entry_date).days


def load_data() -> pd.DataFrame:
    def read(name: str) -> pd.DataFrame:
        df = pd.read_csv(DATA_DIR / name, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["日期"], format="%Y-%m-%d")
        df["close"] = df["收盘"].astype(float)
        return df[["date", "close"]]

    vix = read("vix_full.csv").rename(columns={"close": "vix"})
    spx = read("sp500_full.csv").rename(columns={"close": "spx"})
    return pd.merge(spx, vix, on="date", how="inner").sort_values("date").reset_index(drop=True)


def run_episodes(df: pd.DataFrame, entry_vix: float, exit_vix: float) -> list[Episode]:
    """Enter on the first close above entry_vix, add every day VIX stays above it,
    exit on the first close below exit_vix. No new entry until the current one closes."""
    episodes: list[Episode] = []
    current: Episode | None = None

    for row in df.itertuples():
        if current is None:
            if row.vix > entry_vix:
                current = Episode(
                    entry_date=row.date,
                    entry_spx=row.spx,
                    peak_vix=row.vix,
                    trough_spx=row.spx,
                    buy_prices=[row.spx],
                )
                episodes.append(current)
            continue

        current.bars += 1
        current.peak_vix = max(current.peak_vix, row.vix)
        current.trough_spx = min(current.trough_spx, row.spx)
        if row.vix > entry_vix:
            current.buy_prices.append(row.spx)
        if row.vix < exit_vix:
            current.exit_date = row.date
            current.exit_spx = row.spx
            current = None

    return episodes


def count_vix_spikes(df: pd.DataFrame, threshold: float, gap_bars: int = 0) -> int:
    """Count crossings above threshold; crossings separated by fewer than
    gap_bars quiet days are treated as one spike."""
    above = (df["vix"] > threshold).to_numpy()
    spikes = 0
    quiet = gap_bars
    for flag in above:
        if flag:
            if quiet >= gap_bars:
                spikes += 1
            quiet = 0
        else:
            quiet += 1
    return spikes


def base_rate(df: pd.DataFrame, bars: int) -> tuple[float, float]:
    """Win rate and mean return of every historical holding window of the same length."""
    spx = df["spx"].to_numpy()
    if bars <= 0 or bars >= len(spx):
        return float("nan"), float("nan")
    rets = spx[bars:] / spx[:-bars] - 1.0
    return float((rets > 0).mean() * 100.0), float(rets.mean() * 100.0)


def episodes_frame(df: pd.DataFrame, episodes: list[Episode]) -> pd.DataFrame:
    rows = []
    for i, ep in enumerate(episodes, 1):
        if ep.open_position:
            rows.append(
                {
                    "轮次": i,
                    "入场日期": ep.entry_date.strftime("%Y-%m-%d"),
                    "入场标普": round(ep.entry_spx, 2),
                    "离场日期": "未离场",
                    "离场标普": np.nan,
                    "持有日历天": np.nan,
                    "一次性买入收益%": np.nan,
                    "越跌越买收益%": np.nan,
                    "加仓次数": len(ep.buy_prices),
                    "持有期最深浮亏%": round(ep.paper_loss_pct, 2),
                    "期间VIX最高": round(ep.peak_vix, 2),
                    "同期随机持有胜率%": np.nan,
                    "同期随机持有平均收益%": np.nan,
                }
            )
            continue
        win_rate, mean_ret = base_rate(df, ep.bars)
        rows.append(
            {
                "轮次": i,
                "入场日期": ep.entry_date.strftime("%Y-%m-%d"),
                "入场标普": round(ep.entry_spx, 2),
                "离场日期": ep.exit_date.strftime("%Y-%m-%d"),
                "离场标普": round(ep.exit_spx, 2),
                "持有日历天": ep.hold_days,
                "一次性买入收益%": round(ep.lump_return_pct, 2),
                "越跌越买收益%": round(ep.dca_return_pct, 2),
                "加仓次数": len(ep.buy_prices),
                "持有期最深浮亏%": round(ep.paper_loss_pct, 2),
                "期间VIX最高": round(ep.peak_vix, 2),
                "同期随机持有胜率%": round(win_rate, 1),
                "同期随机持有平均收益%": round(mean_ret, 2),
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, episodes: list[Episode]) -> dict:
    closed = [ep for ep in episodes if not ep.open_position]
    lump = np.array([ep.lump_return_pct for ep in closed])
    dca = np.array([ep.dca_return_pct for ep in closed])
    bars = np.array([ep.bars for ep in closed])
    rates = [base_rate(df, int(b)) for b in bars]

    total_bars = len(df)
    invested_bars = sum(ep.bars for ep in episodes)
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    lump_growth = float(np.prod(1.0 + lump / 100.0))
    dca_growth = float(np.prod(1.0 + dca / 100.0))
    bh_growth = float(df["spx"].iloc[-1] / df["spx"].iloc[0])
    held_days = sum(ep.hold_days for ep in closed)
    idle_years = (years * 365.25 - held_days) / 365.25
    cash_growth = (1.0 + CASH_RATE) ** idle_years
    return {
        "episodes": len(episodes),
        "closed": len(closed),
        "wins": int((lump > 0).sum()),
        "win_rate_pct": float((lump > 0).mean() * 100.0),
        "avg_return_pct": float(lump.mean()),
        "median_return_pct": float(np.median(lump)),
        "worst_return_pct": float(lump.min()),
        "best_return_pct": float(lump.max()),
        "dca_win_rate_pct": float((dca > 0).mean() * 100.0),
        "dca_avg_return_pct": float(dca.mean()),
        "avg_hold_days": float(np.mean([ep.hold_days for ep in closed])),
        "max_hold_days": int(max(ep.hold_days for ep in closed)),
        "worst_paper_loss_pct": float(min(ep.paper_loss_pct for ep in closed)),
        "avg_paper_loss_pct": float(np.mean([ep.paper_loss_pct for ep in closed])),
        "base_win_rate_pct": float(np.mean([r[0] for r in rates])),
        "base_avg_return_pct": float(np.mean([r[1] for r in rates])),
        "time_in_market_pct": invested_bars / total_bars * 100.0,
        "years": years,
        "lump_growth_x": lump_growth,
        "dca_growth_x": dca_growth,
        "buy_hold_growth_x": bh_growth,
        "lump_cagr_pct": (lump_growth ** (1.0 / years) - 1.0) * 100.0,
        "dca_cagr_pct": (dca_growth ** (1.0 / years) - 1.0) * 100.0,
        "buy_hold_cagr_pct": (bh_growth ** (1.0 / years) - 1.0) * 100.0,
        "lump_cash_growth_x": lump_growth * cash_growth,
        "dca_cash_growth_x": dca_growth * cash_growth,
        "lump_cash_cagr_pct": ((lump_growth * cash_growth) ** (1.0 / years) - 1.0) * 100.0,
        "dca_cash_cagr_pct": ((dca_growth * cash_growth) ** (1.0 / years) - 1.0) * 100.0,
    }


def sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for entry in (25.0, 30.0, 35.0, 40.0, 45.0):
        for exit_ in (20.0, 25.0):
            eps = run_episodes(df, entry, exit_)
            closed = [ep for ep in eps if not ep.open_position]
            if not closed:
                continue
            lump = np.array([ep.lump_return_pct for ep in closed])
            bars = [ep.bars for ep in closed]
            rows.append(
                {
                    "入场VIX": f">{entry:.0f}",
                    "离场VIX": f"<{exit_:.0f}",
                    "轮次": len(eps),
                    "胜率%": round(float((lump > 0).mean() * 100.0), 1),
                    "平均收益%": round(float(lump.mean()), 2),
                    "最差收益%": round(float(lump.min()), 2),
                    "平均持有天": round(float(np.mean([ep.hold_days for ep in closed])), 0),
                    "最深浮亏%": round(float(min(ep.paper_loss_pct for ep in closed)), 1),
                    "同期随机持有胜率%": round(
                        float(np.mean([base_rate(df, b)[0] for b in bars])), 1
                    ),
                }
            )
    return pd.DataFrame(rows)


def fig_overview(df: pd.DataFrame, episodes: list[Episode]) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.06,
        subplot_titles=("标普 500（对数坐标）与 15 轮持仓区间", "VIX 收盘"),
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"], y=df["spx"], name="标普500", line=dict(color="#1f2937", width=1.2)
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["vix"], name="VIX", line=dict(color="#f97316", width=1)),
        row=2,
        col=1,
    )

    for ep in episodes:
        end = ep.exit_date if ep.exit_date is not None else df["date"].iloc[-1]
        win = ep.exit_spx is not None and ep.lump_return_pct > 0
        fig.add_vrect(
            x0=ep.entry_date,
            x1=end,
            fillcolor="#10b981" if win else "#ef4444",
            opacity=0.16,
            line_width=0,
            row="all",
        )

    fig.add_trace(
        go.Scatter(
            x=[ep.entry_date for ep in episodes],
            y=[ep.entry_spx for ep in episodes],
            mode="markers",
            name="买入 (VIX>35)",
            marker=dict(color="#ef4444", size=8, symbol="triangle-up"),
        ),
        row=1,
        col=1,
    )
    closed = [ep for ep in episodes if not ep.open_position]
    fig.add_trace(
        go.Scatter(
            x=[ep.exit_date for ep in closed],
            y=[ep.exit_spx for ep in closed],
            mode="markers",
            name="卖出 (VIX<20)",
            marker=dict(color="#10b981", size=8, symbol="triangle-down"),
        ),
        row=1,
        col=1,
    )

    for level, color in ((ENTRY_VIX, "#ef4444"), (EXIT_VIX, "#10b981")):
        fig.add_hline(y=level, line=dict(color=color, dash="dash", width=1), row=2, col=1)

    fig.update_yaxes(type="log", title_text="标普500", row=1, col=1)
    fig.update_yaxes(title_text="VIX", row=2, col=1)
    fig.update_layout(height=680, template="plotly_white", hovermode="x unified")
    return fig


def fig_returns(table: pd.DataFrame) -> go.Figure:
    labels = [f"{r['入场日期'][:7]}<br>第{r['轮次']}轮" for _, r in table.iterrows()]
    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.16,
        subplot_titles=(
            "每轮收益：一次性买入 vs 越跌越买 vs 同期随机持有的平均收益",
            "代价：持有期间最深浮亏",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=table["一次性买入收益%"],
            name="一次性买入",
            marker_color="#2563eb",
            text=[f"{v:.1f}%" for v in table["一次性买入收益%"]],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels, y=table["越跌越买收益%"], name="越跌越买", marker_color="#10b981"
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=table["同期随机持有平均收益%"],
            name="同期随机持有（基准）",
            marker_color="#cbd5e1",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=table["持有期最深浮亏%"],
            name="最深浮亏",
            marker_color="#ef4444",
            text=[f"{v:.0f}%" for v in table["持有期最深浮亏%"]],
            textposition="outside",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1), row=1, col=1)
    fig.update_yaxes(title_text="收益 %", row=1, col=1)
    fig.update_yaxes(title_text="浮亏 %", row=2, col=1)
    fig.update_layout(height=760, template="plotly_white", barmode="group")
    return fig


def _html_table(frame: pd.DataFrame, highlight_col: str | None = None) -> str:
    head = "".join(f"<th>{c}</th>" for c in frame.columns)
    body = ""
    for _, row in frame.iterrows():
        style = ""
        if highlight_col and pd.notna(row[highlight_col]) and row[highlight_col] < 0:
            style = " style='background:#fef2f2'"
        cells = "".join(
            f"<td>{'' if pd.isna(v) else (f'{v:,.2f}' if isinstance(v, float) else v)}</td>"
            for v in row
        )
        body += f"<tr{style}>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_html(df: pd.DataFrame, episodes: list[Episode], stats: dict, table: pd.DataFrame) -> str:
    overview = fig_overview(df, episodes).to_html(
        full_html=False, include_plotlyjs=False, div_id="overview"
    )
    returns = fig_returns(table).to_html(
        full_html=False, include_plotlyjs=False, div_id="returns"
    )
    sens = _html_table(sensitivity(df))
    episodes_html = _html_table(table, highlight_col="一次性买入收益%")
    spikes = {gap: count_vix_spikes(df, ENTRY_VIX, gap) for gap in (5, 21, 63)}
    start, end = df["date"].iloc[0], df["date"].iloc[-1]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>VIX&gt;35 抄底说法的历史验证</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7;color:#1f2937}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{color:#2563eb;margin-top:0}}
table{{width:100%;border-collapse:collapse;font-size:.88rem}}
th,td{{padding:8px 10px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}}
.item{{background:#f8fafc;padding:12px;border-radius:8px}}
.num{{font-size:1.5rem;font-weight:700;color:#2563eb}}
.num.bad{{color:#ef4444}} .num.good{{color:#10b981}}
.verdict{{border-left:4px solid #2563eb;background:#f8fafc;padding:12px 16px;margin:12px 0}}
.verdict.yes{{border-color:#10b981}} .verdict.no{{border-color:#ef4444}}
.quote{{background:#fffbeb;border-left:4px solid #f59e0b;padding:12px 16px;font-size:.92rem}}
.note{{color:#6b7280;font-size:.85rem}}
</style>
</head>
<body>
<h1>「VIX&gt;35 抄底、VIX&lt;20 卖出」——历史数据验证</h1>
<p class="note">数据：CBOE 官方 VIX 与标普 500 日收盘价，{start:%Y-%m-%d} → {end:%Y-%m-%d}，共 {len(df):,} 个交易日。
规则：VIX 收盘 &gt;{ENTRY_VIX:.0f} 当日收盘买入，持仓期间 VIX 仍 &gt;{ENTRY_VIX:.0f} 则等额加仓（「越跌越买」），
VIX 收盘首次 &lt;{EXIT_VIX:.0f} 当日收盘卖出；一轮未结束不重复开仓；不计手续费、滑点与股息。</p>

<div class="card">
<h2>被验证的说法</h2>
<div class="quote">「当 VIX 大于 35 的时候，忽略市场恐慌情绪，直接入场抄底，越跌越买，等 VIX 低于 20 的时候再卖出。
过去 <b>32 次</b>出现 VIX 大于 35，抄底基本都赚了，<b>只有一次亏钱</b>，那是 2008 年金融危机期间。」</div>
</div>

<div class="card">
<h2>结论速览</h2>
<div class="grid">
  <div class="item"><div>完整轮次</div><div class="num">{stats['episodes']}</div><div class="note">不是 32 次</div></div>
  <div class="item"><div>一次性买入胜率</div><div class="num good">{stats['win_rate_pct']:.1f}%</div><div class="note">14 胜 1 负</div></div>
  <div class="item"><div>越跌越买胜率</div><div class="num good">{stats['dca_win_rate_pct']:.0f}%</div><div class="note">15 轮全胜</div></div>
  <div class="item"><div>唯一亏损</div><div class="num bad">{stats['worst_return_pct']:.2f}%</div><div class="note">2008-09 入场</div></div>
  <div class="item"><div>同期随机持有胜率</div><div class="num">{stats['base_win_rate_pct']:.1f}%</div><div class="note">真正的对照组</div></div>
  <div class="item"><div>最深浮亏</div><div class="num bad">{stats['worst_paper_loss_pct']:.1f}%</div><div class="note">2008 那轮</div></div>
</div>

<div class="verdict yes"><b>成立的部分：</b>胜率确实高。一次性买入 {stats['win_rate_pct']:.1f}%（{stats['wins']}/{stats['closed']}），
平均每轮 {stats['avg_return_pct']:.2f}%；而且<b>唯一亏损的那轮正是 2008 年 9 月入场</b>（{stats['worst_return_pct']:.2f}%），与说法完全吻合。
若真的执行「越跌越买」，2008 那轮反而变成 +{[e.dca_return_pct for e in episodes if e.entry_date.year == 2008][0]:.1f}%，15 轮胜率 100%。</div>

<div class="verdict no"><b>不成立的部分：</b>次数对不上。1990 年以来按这套规则只有 <b>{stats['episodes']} 轮</b>，
不是 32 次。换几种口径数 VIX 上穿 35 的独立次数：间隔 5 个交易日算 {spikes[5]} 次、间隔 1 个月算 {spikes[21]} 次、
间隔 1 季度算 {spikes[63]} 次，没有一种口径能得到 32。</div>

<div class="verdict"><b>被隐去的部分：</b>①「胜率高」有很大一部分来自股市本身长期上涨——同样长度的随机持有期胜率就有
{stats['base_win_rate_pct']:.1f}%，策略的超额优势是 <b>+{stats['win_rate_pct'] - stats['base_win_rate_pct']:.1f} 个百分点</b>，真实但没有「近乎 100%」那么神。
②「大胆上」的代价是最深 {stats['worst_paper_loss_pct']:.1f}% 的浮亏和最长 {stats['max_hold_days']} 天的煎熬。
③ 36.7 年只在场 {stats['time_in_market_pct']:.1f}% 的时间，总收益远不如躺着不动。</div>
</div>

<div class="card">
<h2>高胜率 ≠ 高收益</h2>
<table>
<thead><tr><th>做法</th><th>36.7 年累计</th><th>年化</th><th>在场时间</th></tr></thead>
<tbody>
<tr><td>VIX&gt;35 一次性买入</td><td>{stats['lump_growth_x']:.2f}x</td><td>{stats['lump_cagr_pct']:.2f}%</td><td>{stats['time_in_market_pct']:.1f}%</td></tr>
<tr><td>VIX&gt;35 越跌越买</td><td>{stats['dca_growth_x']:.2f}x</td><td>{stats['dca_cagr_pct']:.2f}%</td><td>{stats['time_in_market_pct']:.1f}%</td></tr>
<tr><td>同上，空仓期按 {CASH_RATE*100:.0f}% 计息</td><td>{stats['dca_cash_growth_x']:.2f}x</td><td>{stats['dca_cash_cagr_pct']:.2f}%</td><td>100%</td></tr>
<tr style="background:#ecfdf5"><td><b>一直持有标普500</b></td><td><b>{stats['buy_hold_growth_x']:.2f}x</b></td><td><b>{stats['buy_hold_cagr_pct']:.2f}%</b></td><td>100%</td></tr>
</tbody>
</table>
<p class="note">口径说明：标普 500 用价格指数，未计股息；若计入股息，买入持有的优势会进一步扩大。
这说明这套规则的价值在于「恐慌时敢不敢加仓」，而不是「靠它替代长期持有」。</p>
</div>

<div class="card">
<h2>15 轮的位置</h2>
{overview}
<p class="note">绿色区间＝该轮盈利，红色区间＝亏损。信号几乎全部落在真正的危机里：1990 海湾战争、1997 亚洲金融危机、
1998 俄债/LTCM、2001 911、2002 熊市、2008 雷曼、2010 闪崩、2011 美债降级、2015 人民币贬值、2018 波动率末日、
2018 加息恐慌、2020 新冠、2022 俄乌、2024 日元套息平仓、2025 关税冲击。</p>
</div>

<div class="card">
<h2>每轮收益与代价</h2>
{returns}
</div>

<div class="card">
<h2>逐轮明细</h2>
{episodes_html}
<p class="note">「同期随机持有」＝在 1990 年以来的全部历史中，任取一个同样长度的持有期的胜率与平均收益，用来判断这一轮是否真的赢在择时。
2008 那轮的 -3.32% 是价格指数口径，若计入期间约 3% 的股息，实际接近打平。</p>
</div>

<div class="card">
<h2>阈值敏感性</h2>
{sens}
<p class="note">阈值越高、越少触发，胜率和收益越好（VIX&gt;40 历史上 9 轮全胜），但机会更稀少；
把门槛降到 25 就明显退化。说明「35」这个数量级确实抓住了极端恐慌，但也意味着<b>样本极少</b>——
15 个样本的 93% 胜率，统计上不足以支撑「近乎 100%」的断言。</p>
</div>

<p class="note">本页仅供学习与研究，不构成任何投资建议。历史回测不代表未来表现。</p>
</body>
</html>"""


def main() -> None:
    df = load_data()
    episodes = run_episodes(df, ENTRY_VIX, EXIT_VIX)
    stats = summarize(df, episodes)
    table = episodes_frame(df, episodes)

    print(f"数据区间: {df['date'].iloc[0]:%Y-%m-%d} → {df['date'].iloc[-1]:%Y-%m-%d} ({len(df)} 交易日)")
    print(f"VIX>35 的交易日: {(df['vix'] > ENTRY_VIX).sum()} 天")
    for gap in (0, 5, 21, 63):
        print(f"VIX 上穿 35 次数（间隔≥{gap}个交易日才算新一次）: {count_vix_spikes(df, ENTRY_VIX, gap)}")
    print(f"按策略规则的完整轮次: {stats['episodes']}（已平仓 {stats['closed']}）")
    print(
        f"胜率 {stats['win_rate_pct']:.1f}% | 平均 {stats['avg_return_pct']:.2f}% | "
        f"最差 {stats['worst_return_pct']:.2f}% | 最好 {stats['best_return_pct']:.2f}%"
    )
    print(
        f"同长度随机持有基准胜率 {stats['base_win_rate_pct']:.1f}% | "
        f"平均 {stats['base_avg_return_pct']:.2f}%"
    )
    print(
        f"平均持有 {stats['avg_hold_days']:.0f} 天 | 最长 {stats['max_hold_days']} 天 | "
        f"最深浮亏 {stats['worst_paper_loss_pct']:.1f}% | 在市时间 {stats['time_in_market_pct']:.1f}%"
    )
    print(
        f"越跌越买: 胜率 {stats['dca_win_rate_pct']:.1f}% | 平均 {stats['dca_avg_return_pct']:.2f}%"
    )
    print(
        f"{stats['years']:.1f} 年复利: 一次性 {stats['lump_growth_x']:.2f}x "
        f"({stats['lump_cagr_pct']:.2f}%/年) | 越跌越买 {stats['dca_growth_x']:.2f}x "
        f"({stats['dca_cagr_pct']:.2f}%/年) | 买入持有 {stats['buy_hold_growth_x']:.2f}x "
        f"({stats['buy_hold_cagr_pct']:.2f}%/年)"
    )
    print(
        f"空仓期按 {CASH_RATE*100:.0f}% 计息后: 一次性 {stats['lump_cash_growth_x']:.2f}x "
        f"({stats['lump_cash_cagr_pct']:.2f}%/年) | 越跌越买 {stats['dca_cash_growth_x']:.2f}x "
        f"({stats['dca_cash_cagr_pct']:.2f}%/年)"
    )
    print(table.to_string(index=False))
    sens = sensitivity(df)
    print(sens.to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "vix35_panic_episodes.csv", index=False, encoding="utf-8-sig")
    sens.to_csv(OUT_DIR / "vix35_panic_sensitivity.csv", index=False, encoding="utf-8-sig")
    report = OUT_DIR / "vix35_panic_claim_report.html"
    report.write_text(build_html(df, episodes, stats, table), encoding="utf-8")
    print(f"报告: {report}")

    for fig, name in (
        (fig_overview(df, episodes), "vix35_panic_overview.png"),
        (fig_returns(table), "vix35_panic_returns.png"),
    ):
        fig.update_layout(font=dict(family="PingFang SC, Heiti SC, sans-serif", size=13))
        fig.write_image(OUT_DIR / name, width=1500, scale=2)
        print(f"图片: {OUT_DIR / name}")


if __name__ == "__main__":
    main()
