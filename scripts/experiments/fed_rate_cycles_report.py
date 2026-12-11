#!/usr/bin/env python3
"""Fed hiking / cutting cycles since 1982, with S&P 500 and SSE Composite over each cycle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "historical_data"
OUT_DIR = ROOT / "report" / "experiments"

# Moves already announced but not yet in FRED (FRED stamps the effective date).
ANNOUNCED = [("2026-09-17", 4.00)]  # FOMC 2026-09-16, first hike since 2023
MIN_CYCLE_PCT = 0.50  # runs smaller than 50bp are noise unless they stand alone
MAX_MERGE_GAP_DAYS = 366  # a pause longer than this always separates cycles


@dataclass
class Cycle:
    direction: str
    start: pd.Timestamp
    end: pd.Timestamp
    rate_from: float
    rate_to: float
    moves: int
    ongoing: bool = False

    @property
    def basis_points(self) -> int:
        return int(round((self.rate_to - self.rate_from) * 100))

    @property
    def months(self) -> float:
        return (self.end - self.start).days / 30.44


def load_rate() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fed_funds_target.csv", encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"])
    df = df[["date", "利率"]].rename(columns={"利率": "rate"})
    extra = [
        {"date": pd.Timestamp(d), "rate": v}
        for d, v in ANNOUNCED
        if pd.Timestamp(d) > df["date"].iloc[-1]
    ]
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    return df.sort_values("date").reset_index(drop=True)


def load_index(name: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / name, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"])
    return pd.Series(df["收盘"].astype(float).values, index=df["date"]).sort_index()


def load_yields() -> dict[str, pd.Series]:
    df = pd.read_csv(DATA_DIR / "treasury_yields.csv", encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"])
    df = df.set_index("date").sort_index()
    return {col: df[col].dropna() for col in ("10年", "30年")}


def _raw_runs(rate: pd.DataFrame) -> list[dict]:
    """Group consecutive rate changes that move in the same direction."""
    changes = rate[rate["rate"].diff().fillna(0) != 0].copy()
    changes["prev"] = rate["rate"].shift(1).loc[changes.index]

    runs: list[dict] = []
    for row in changes.itertuples():
        up = row.rate > row.prev
        if runs and runs[-1]["up"] == up:
            runs[-1]["end"] = row.date
            runs[-1]["to"] = row.rate
            runs[-1]["moves"] += 1
        else:
            runs.append(
                {
                    "up": up,
                    "start": row.date,
                    "end": row.date,
                    "from": row.prev,
                    "to": row.rate,
                    "moves": 1,
                }
            )
    return runs


def _merge_noise(runs: list[dict]) -> list[dict]:
    """Absorb sub-50bp reversals back into the surrounding trend, unless a long
    pause separates them (an isolated move after a year of no action is its own event)."""
    while True:
        for i in range(1, len(runs) - 1):
            run = runs[i]
            if abs(run["to"] - run["from"]) >= MIN_CYCLE_PCT:
                continue
            gap_before = (run["start"] - runs[i - 1]["end"]).days
            gap_after = (runs[i + 1]["start"] - run["end"]).days
            if gap_before > MAX_MERGE_GAP_DAYS or gap_after > MAX_MERGE_GAP_DAYS:
                continue
            merged = {
                "up": runs[i - 1]["up"],
                "start": runs[i - 1]["start"],
                "end": runs[i + 1]["end"],
                "from": runs[i - 1]["from"],
                "to": runs[i + 1]["to"],
                "moves": runs[i - 1]["moves"] + run["moves"] + runs[i + 1]["moves"],
            }
            runs = runs[: i - 1] + [merged] + runs[i + 2 :]
            break
        else:
            return runs


def build_cycles(rate: pd.DataFrame) -> list[Cycle]:
    last_date = rate["date"].iloc[-1]
    cycles = []
    for run in _merge_noise(_raw_runs(rate)):
        cycles.append(
            Cycle(
                direction="加息" if run["up"] else "降息",
                start=run["start"],
                end=run["end"],
                rate_from=run["from"],
                rate_to=run["to"],
                moves=run["moves"],
                ongoing=run["end"] == last_date,
            )
        )
    return cycles


def _value_at(series: pd.Series, when: pd.Timestamp) -> float:
    """Last close at or before the given date."""
    sub = series.loc[:when]
    return float(sub.iloc[-1]) if len(sub) else float("nan")


def cycle_return(series: pd.Series, cycle: Cycle, data_end: pd.Timestamp) -> float:
    if cycle.start < series.index[0] or cycle.start == cycle.end:
        return float("nan")
    end = min(cycle.end, data_end)
    start_val, end_val = _value_at(series, cycle.start), _value_at(series, end)
    if not np.isfinite(start_val) or not np.isfinite(end_val):
        return float("nan")
    return (end_val / start_val - 1.0) * 100.0


def yield_change_bp(series: pd.Series, cycle: Cycle, data_end: pd.Timestamp) -> float:
    if cycle.start < series.index[0] or cycle.start == cycle.end:
        return float("nan")
    end = min(cycle.end, data_end)
    start_val, end_val = _value_at(series, cycle.start), _value_at(series, end)
    if not np.isfinite(start_val) or not np.isfinite(end_val):
        return float("nan")
    return (end_val - start_val) * 100.0


def cycles_frame(
    cycles: list[Cycle], spx: pd.Series, sse: pd.Series, yields: dict[str, pd.Series]
) -> pd.DataFrame:
    data_end = max(spx.index[-1], sse.index[-1])
    rows = []
    for c in cycles:
        rows.append(
            {
                "方向": c.direction + ("（进行中）" if c.ongoing else ""),
                "起（首次操作）": c.start.strftime("%Y-%m-%d"),
                "止（末次操作）": "至今" if c.ongoing else c.end.strftime("%Y-%m-%d"),
                "持续月数": round(c.months, 1),
                "政策利率": f"{c.rate_from:.2f}% → {c.rate_to:.2f}%",
                "政策幅度bp": c.basis_points,
                "10年国债bp": np.round(yield_change_bp(yields["10年"], c, data_end)),
                "30年国债bp": np.round(yield_change_bp(yields["30年"], c, data_end)),
                "标普500涨跌%": round(cycle_return(spx, c, data_end), 1),
                "上证指数涨跌%": round(cycle_return(sse, c, data_end), 1),
            }
        )
    return pd.DataFrame(rows)


def fig_overview(
    rate: pd.DataFrame,
    spx: pd.Series,
    sse: pd.Series,
    yields: dict[str, pd.Series],
    cycles: list[Cycle],
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.4, 0.3, 0.3],
        vertical_spacing=0.05,
        subplot_titles=(
            "政策利率与长端国债收益率（联邦基金目标利率 1982 起；2008 年后为区间上限）",
            "标普 500（对数坐标）",
            "上证指数（对数坐标，1990-12 起）",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=rate["date"],
            y=rate["rate"],
            name="联邦基金利率",
            line=dict(color="#1f2937", width=1.4, shape="hv"),
        ),
        row=1,
        col=1,
    )
    for key, color in (("10年", "#0891b2"), ("30年", "#7c3aed")):
        series = yields[key]
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=f"{key}期国债",
                line=dict(color=color, width=1),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(x=spx.index, y=spx.values, name="标普500", line=dict(color="#2563eb", width=1.1)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=sse.index, y=sse.values, name="上证指数", line=dict(color="#dc2626", width=1.1)),
        row=3,
        col=1,
    )

    for c in cycles:
        fig.add_vrect(
            x0=c.start,
            x1=c.end,
            fillcolor="#ef4444" if c.direction == "加息" else "#10b981",
            opacity=0.15,
            line_width=0,
            row="all",
        )

    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_yaxes(type="log", row=3, col=1)
    fig.update_xaxes(range=[rate["date"].iloc[0], rate["date"].iloc[-1]])
    fig.update_layout(height=900, template="plotly_white", hovermode="x unified")
    return fig


def fig_small_multiples(cycles: list[Cycle], spx: pd.Series, sse: pd.Series) -> go.Figure:
    shown = [c for c in cycles if c.start >= sse.index[0] and c.start != c.end]
    cols = 4
    rows = int(np.ceil(len(shown) / cols))
    titles = [
        f"{c.direction} {c.start:%Y-%m}→{'至今' if c.ongoing else f'{c.end:%Y-%m}'}"
        f"（{c.basis_points:+d}bp）"
        for c in shown
    ]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=0.09)

    for i, c in enumerate(shown):
        r, col = divmod(i, cols)
        r += 1
        col += 1
        end = c.end
        for series, name, color in ((spx, "标普500", "#2563eb"), (sse, "上证指数", "#dc2626")):
            seg = series.loc[max(c.start, series.index[0]) : end]
            if len(seg) < 2:
                continue
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(seg))),
                    y=(seg / seg.iloc[0] * 100).values,
                    name=name,
                    legendgroup=name,
                    showlegend=(i == 0),
                    line=dict(color=color, width=1.6),
                    hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>",
                ),
                row=r,
                col=col,
            )
        fig.add_hline(y=100, line=dict(color="#94a3b8", width=1, dash="dot"), row=r, col=col)

    fig.update_xaxes(showticklabels=False)
    fig.update_layout(
        height=260 * rows,
        template="plotly_white",
        title_text="每轮周期内的走势（周期起点＝100，横轴为周期内交易日）",
    )
    return fig


def fig_cycle_returns(table: pd.DataFrame) -> go.Figure:
    labels = [
        f"{row['方向'].replace('（进行中）', '')}<br>{row['起（首次操作）'][:7]}"
        for _, row in table.iterrows()
    ]
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.16,
        subplot_titles=("每轮周期内两个股指的涨跌幅", "每轮周期内长端国债收益率的变动（bp）"),
    )
    for col, name, color in (
        ("标普500涨跌%", "标普500", "#2563eb"),
        ("上证指数涨跌%", "上证指数", "#dc2626"),
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=table[col],
                name=name,
                marker_color=color,
                text=[("" if pd.isna(v) else f"{v:.0f}%") for v in table[col]],
                textposition="outside",
            ),
            row=1,
            col=1,
        )
    for col, name, color in (
        ("10年国债bp", "10年期", "#0891b2"),
        ("30年国债bp", "30年期", "#7c3aed"),
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=table[col],
                name=name,
                marker_color=color,
                text=[("" if pd.isna(v) else f"{v:.0f}") for v in table[col]],
                textposition="outside",
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1), row=2, col=1)
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="bp", row=2, col=1)
    fig.update_layout(height=820, template="plotly_white", barmode="group")
    return fig


def _html_table(frame: pd.DataFrame) -> str:
    head = "".join(f"<th>{c}</th>" for c in frame.columns)
    body = ""
    for _, row in frame.iterrows():
        style = " style='background:#fef2f2'" if "加息" in row["方向"] else " style='background:#f0fdf4'"
        cells = "".join(
            f"<td>{'—' if pd.isna(v) else (f'{v:g}' if isinstance(v, float) else v)}</td>"
            for v in row
        )
        body += f"<tr{style}>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_html(rate, spx, sse, yields, cycles, table) -> str:
    overview = fig_overview(rate, spx, sse, yields, cycles).to_html(
        full_html=False, include_plotlyjs=False, div_id="overview"
    )
    multiples = fig_small_multiples(cycles, spx, sse).to_html(
        full_html=False, include_plotlyjs=False, div_id="multiples"
    )
    bars = fig_cycle_returns(table).to_html(
        full_html=False, include_plotlyjs=False, div_id="bars"
    )

    hikes = table[table["方向"].str.startswith("加息")]
    cuts = table[table["方向"].str.startswith("降息")]
    spx_hike = hikes["标普500涨跌%"].mean()
    spx_cut = cuts["标普500涨跌%"].mean()
    sse_hike = hikes["上证指数涨跌%"].mean()
    sse_cut = cuts["上证指数涨跌%"].mean()
    y10_hike, y10_cut = hikes["10年国债bp"].mean(), cuts["10年国债bp"].mean()
    y30_hike, y30_cut = hikes["30年国债bp"].mean(), cuts["30年国债bp"].mean()
    current = cycles[-1]
    y10_now = yields["10年"].iloc[-1]
    y30_now = yields["30年"].iloc[-1]
    curve = (y30_now - y10_now) * 100

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>美联储加息 / 降息周期与两地股市</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7;color:#1f2937}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{color:#2563eb;margin-top:0}}
table{{width:100%;border-collapse:collapse;font-size:.88rem}}
th,td{{padding:8px 10px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}}
.item{{background:#f8fafc;padding:12px;border-radius:8px}}
.num{{font-size:1.4rem;font-weight:700;color:#2563eb}}
.num.red{{color:#dc2626}}
.note{{color:#6b7280;font-size:.85rem}}
.hl{{background:#fffbeb;border-left:4px solid #f59e0b;padding:12px 16px;margin:12px 0}}
</style>
</head>
<body>
<h1>美联储加息 / 降息周期与标普 500、上证指数</h1>
<p class="note">利率：FRED 联邦基金目标利率（1982-09 起；2008-12 后取目标区间上限）、10 年期与 30 年期国债收益率（FRED，恒定期限）。
股指：标普 500（CBOE，收盘价）、上证指数（新浪，1990-12-19 起）。数据截至 {spx.index[-1]:%Y-%m-%d}。</p>

<div class="hl"><b>当下：</b>2026-09-16 FOMC 以 12:0 全票加息 25bp 至 3.75%–4.00%，<b>自 2026-09-17 生效</b>，
是 2023 年 7 月以来的首次加息，也意味着 2024-09 开启的降息周期（累计 −{abs(cycles[-2].basis_points)}bp）已经结束，
<b>新一轮加息周期从 {current.start:%Y-%m-%d} 开始</b>。点阵图显示年内可能还有一次。
当前 10 年期国债 {y10_now:.2f}%、30 年期 {y30_now:.2f}%，期限利差 {curve:.0f}bp——长端利率已经在政策利率（4.00%）之上，
说明市场定价的是"通胀黏、利率长期高"，而不是短期衰退。</div>

<div class="card">
<h2>周期内平均表现</h2>
<div class="grid">
  <div class="item"><div>加息周期 · 标普500 平均</div><div class="num">{spx_hike:+.1f}%</div><div class="note">{hikes['标普500涨跌%'].notna().sum()} 轮完整周期</div></div>
  <div class="item"><div>降息周期 · 标普500 平均</div><div class="num">{spx_cut:+.1f}%</div><div class="note">{cuts['标普500涨跌%'].notna().sum()} 轮完整周期</div></div>
  <div class="item"><div>加息周期 · 上证 平均</div><div class="num red">{sse_hike:+.1f}%</div><div class="note">{hikes['上证指数涨跌%'].notna().sum()} 轮（1990-12 起）</div></div>
  <div class="item"><div>降息周期 · 上证 平均</div><div class="num red">{sse_cut:+.1f}%</div><div class="note">{cuts['上证指数涨跌%'].notna().sum()} 轮（1990-12 起）</div></div>
  <div class="item"><div>加息周期 · 10年国债</div><div class="num">{y10_hike:+.0f}bp</div><div class="note">30年：{y30_hike:+.0f}bp</div></div>
  <div class="item"><div>降息周期 · 10年国债</div><div class="num">{y10_cut:+.0f}bp</div><div class="note">30年：{y30_cut:+.0f}bp</div></div>
</div>
<p class="note">注意方向：历史上<b>加息周期里股市多数是涨的</b>（加息通常发生在经济与盈利扩张期），
而<b>降息周期反而常常伴随下跌</b>（降息多为衰退或危机的应对）。这与"加息＝利空、降息＝利好"的直觉相反。<br/>
长端利率的跟随程度远低于政策利率：加息周期政策利率平均变动 {hikes['政策幅度bp'].mean():+.0f}bp，
10 年期只动 {y10_hike:+.0f}bp、30 年期 {y30_hike:+.0f}bp；降息周期政策利率平均 {cuts['政策幅度bp'].mean():+.0f}bp，
10 年期 {y10_cut:+.0f}bp、30 年期 {y30_cut:+.0f}bp。期限越长、对短期政策越钝——30 年期几乎只反映长期通胀与增长预期。</p>
</div>

<div class="card">
<h2>历次周期一览</h2>
{_html_table(table)}
<p class="note">周期定义：连续同向操作为一轮，起点＝该轮首次操作日、终点＝末次操作日；
幅度不足 50bp 的反向小操作并入所处趋势，但若与前后操作间隔超过 12 个月则单独成段（如 1997-03 的单次加息）。
红底＝加息，绿底＝降息。涨跌幅按周期起止日收盘价计算，未计股息。</p>
</div>

<div class="card">
<h2>总览：政策利率、长端国债与两地股市</h2>
{overview}
<p class="note">红色阴影＝加息周期，绿色阴影＝降息周期。第一格里黑线是政策利率（台阶状），
青线 10 年期、紫线 30 年期：政策利率高出长端时即为收益率曲线倒挂，历史上多次出现在衰退之前。</p>
</div>

<div class="card">
<h2>逐周期走势对比</h2>
{multiples}
</div>

<div class="card">
<h2>涨跌幅对比</h2>
{bars}
<p class="note">上证指数在 1990 年代初样本极端（1992 年前后单日涨跌可达数十个百分点），早期几轮的数字参考意义有限。</p>
</div>

<p class="note">本页仅供学习与研究，不构成任何投资建议。历史规律不代表未来表现。</p>
</body>
</html>"""


def main() -> None:
    rate = load_rate()
    spx = load_index("sp500_full.csv")
    sse = load_index("sse_composite_full.csv")
    yields = load_yields()
    cycles = build_cycles(rate)
    table = cycles_frame(cycles, spx, sse, yields)

    print(f"利率数据: {rate['date'].iloc[0]:%Y-%m-%d} → {rate['date'].iloc[-1]:%Y-%m-%d}")
    print(f"识别出 {len(cycles)} 轮周期")
    print(table.to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "fed_rate_cycles.csv", index=False, encoding="utf-8-sig")
    report = OUT_DIR / "fed_rate_cycles_report.html"
    report.write_text(build_html(rate, spx, sse, yields, cycles, table), encoding="utf-8")
    print(f"报告: {report}")

    for fig, name in (
        (fig_overview(rate, spx, sse, yields, cycles), "fed_rate_cycles_overview.png"),
        (fig_small_multiples(cycles, spx, sse), "fed_rate_cycles_multiples.png"),
        (fig_cycle_returns(table), "fed_rate_cycles_returns.png"),
    ):
        fig.update_layout(font=dict(family="PingFang SC, Heiti SC, sans-serif", size=13))
        fig.write_image(OUT_DIR / name, width=1500, scale=2)
        print(f"图片: {OUT_DIR / name}")


if __name__ == "__main__":
    main()
