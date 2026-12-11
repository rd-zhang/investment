#!/usr/bin/env python3
"""Generate interactive portfolio playbook HTML report for the 6-bucket + cash allocation system."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
HFQ_DIR = ROOT / "historical_data" / "hfq"
GOLD_PATH = ROOT / "heatmap_data" / "prices" / "gold.csv"
OUT_HTML = ROOT / "report" / "portfolio_allocation_playbook.html"


@dataclass(frozen=True)
class BucketSpec:
    bucket_id: str
    name: str
    alloc_pct: int
    color: str
    role: str
    buy_rule: str
    sell_rule: str
    risk_rule: str


BUCKETS: dict[str, BucketSpec] = {
    "cash_daily": BucketSpec(
        "0A",
        "日常备用金",
        8,
        "#94a3b8",
        "家庭日常花销与 3~6 个月刚性应急（货币基金 / 活期理财）。",
        "发薪或大额收入后优先补足至 8%。",
        "仅限家庭生活/医疗/突发刚性支出，绝不挪入股市。",
        "与投资账户物理隔离。",
    ),
    "cash_bullet": BucketSpec(
        "0B",
        "预留抄底子弹",
        12,
        "#64748b",
        "专供恐慌抄底、周期底、黄金坑的机动弹药（短债 / 国债逆回购 / 货基）。",
        "平时吃息待机；当第 2/4/5 类止盈或大盘高估减仓时回笼至此。",
        "仅当第 1 类恐慌双信号或第 2/4/5 类触发深跌档位时分批打入。",
        "单次触发最多动用子弹的 1/3，防止半山腰打光。",
    ),
    "core": BucketSpec(
        "1",
        "核心底仓 + 恐慌加仓",
        32,
        "#2563eb",
        "组合长期复利压舱石（高股息压舱 + 美股宽基 + 防守配置）。",
        "底仓 75% 长期持有；战术 25% 触发 S01 恐慌信号（美股 VIX≥27 且日跌≤-1.5%，A 股波动率>中位数×1.15 且日跌≤-3%）或 S02 回撤 -8%/-12%/-18% 时加仓；创业板ETF(159915) 按 S12 比值 < 0.40 分批买入。",
        "核心底仓不轻易清仓；战术加仓部分在 VIX≤22、或创新高/大幅高估（>MA250×1.15）时止盈；159915 在创业板/中证红利比值 > 0.60 减半、> 0.65 清仓并切换至红利资产。",
        "高股息防线 + 美股宽基分散，单只个股不超组合 10%。",
    ),
    "growth_swing": BucketSpec(
        "2",
        "成长/消费：低底仓 + 高抛低吸",
        16,
        "#16a34a",
        "长期复利强（CAGR 10%~22%）但回撤深（-55%~-75%），靠低吸高减增厚。",
        "保留 30%~40% 基础底仓；较 180 日高点回撤 -15% / -25% / -35% 分三档重仓加码。",
        "创 1 年新高或高于 MA200 × 1.20 且估值/情绪偏热时，分批减仓至 30%~40% 底仓线，利润回笼子弹。",
        "绝不在近高点（如 360 日回撤 > -5%）追涨加仓。",
    ),
    "value_band": BucketSpec(
        "3",
        "低斜率估值波段 / 股债再平衡",
        8,
        "#0891b2",
        "10 年斜率偏低（2%~8%）且周期震荡，赚估值修复与再平衡收益。",
        "沪深300 按 S11 年度股债再平衡；个股在较 120 日高点回撤 -12%~-20% 且处于 BB(20,2) 下轨下方（%B < 10%）分批买。",
        "反弹至 BB(20,2) 上轨（%B > 90%）或较成本盈利 +15%~25% 时分批兑现。",
        "不把波段票熬成长期死扛仓。",
    ),
    "golden_pit": BucketSpec(
        "4",
        "高波黄金坑短线",
        4,
        "#f59e0b",
        "极高波动（50%~62%）情绪超跌博弈，快进快出。",
        "平时 100% 空仓；仅当 360 日回撤 ≤ -45% 且出现短期恐慌放量杀跌（LOF 需叠加低溢价）时小仓位分批进。",
        "快进快出：反弹盈利 +15%~25% 或站上 MA60 无法延续时止盈；持有超过 60 个交易日无起色无条件撤退。",
        "总仓位严格封顶 4%，绝不补仓摊平到重仓。",
    ),
    "cycle": BucketSpec(
        "5",
        "强周期大波段",
        10,
        "#dc2626",
        "3~4 年产业景气周期（猪/化工/资源/油气/重卡），持股 6 个月~2 年。",
        "行业亏损/景气冰点 + 360 日深跌 -35% / -45% / -55% 左侧分三批建仓（牧原/紫金可留 20% 底仓，ETF/小盘平时空仓）。",
        "不赚 10% 就跑：等产业景气拐点兑现，满足「站上 MA120 且盈利 ≥ 35%」或「自底部反弹 ≥ 50%」后分批清仓。",
        "景气下行初期坚决不接飞刀，等行业产能去化信号。",
    ),
    "physical_gold": BucketSpec(
        "6",
        "极端避险（实物黄金）",
        10,
        "#eab308",
        "银行投资金条/金币离线保管，对冲战争、全球金融危机与极端信用风险。",
        "按家庭资产固定 10% 分批定投或黄金大回撤（-15% 以上）补足至目标比例。",
        "只买不轻易卖，不参与日常波段与年度权益再平衡；仅在极端危机落地或家庭重大重构时启用。",
        "脱离券商账户，物理分散保管。",
    ),
}

ASSETS: list[tuple[str, str, str, str]] = [
    # (code, name, kind, bucket_key)
    ("512890", "红利低波ETF", "etf", "core"),
    ("600900", "长江电力", "ashare", "core"),
    ("513530", "港股通红利ETF", "etf", "core"),
    ("03441", "南方东西精选", "hk", "core"),
    ("513300", "纳斯达克ETF华夏", "etf", "core"),
    ("159915", "创业板ETF", "etf", "core"),
    ("601088", "中国神华", "ashare", "core"),
    ("518880", "黄金ETF", "etf", "core"),
    ("159985", "豆粕ETF", "etf", "core"),
    ("600809", "山西汾酒", "ashare", "growth_swing"),
    ("002832", "比音勒芬", "ashare", "growth_swing"),
    ("00388", "香港交易所", "hk", "growth_swing"),
    ("600066", "宇通客车", "ashare", "growth_swing"),
    ("600177", "雅戈尔", "ashare", "growth_swing"),
    ("159529", "标普消费ETF景顺", "etf", "growth_swing"),
    ("510300", "沪深300ETF", "etf", "value_band"),
    ("601985", "中国核电", "ashare", "value_band"),
    ("601166", "兴业银行", "ashare", "value_band"),
    ("600035", "楚天高速", "ashare", "value_band"),
    ("09863", "零跑汽车", "hk", "golden_pit"),
    ("09896", "名创优品", "hk", "golden_pit"),
    ("161226", "国投白银LOF", "etf", "golden_pit"),
    ("002714", "牧原股份", "ashare", "cycle"),
    ("159865", "养殖ETF", "etf", "cycle"),
    ("159870", "化工ETF鹏华", "etf", "cycle"),
    ("000510", "新金路", "ashare", "cycle"),
    ("601899", "紫金矿业", "ashare", "cycle"),
    ("000338", "潍柴动力", "ashare", "cycle"),
    ("601857", "中国石油", "ashare", "cycle"),
    ("600028", "中国石化", "ashare", "cycle"),
]


def load_series(code: str, kind: str) -> pd.Series:
    fname = f"{code}_hk_hfq.csv" if kind == "hk" else f"{code}_hfq.csv"
    df = pd.read_csv(HFQ_DIR / fname, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"])
    return df.set_index("date")["收盘"].astype(float).sort_index()


def load_gold_spot() -> pd.Series:
    df = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")
    col_d = "日期" if "日期" in df.columns else df.columns[0]
    col_c = "收盘" if "收盘" in df.columns else ("close" if "close" in df.columns else df.columns[1])
    df["date"] = pd.to_datetime(df[col_d])
    return df.set_index("date")[col_c].astype(float).sort_index()


def compute_asset_rows() -> pd.DataFrame:
    rows = []
    for code, name, kind, bkey in ASSETS:
        s = load_series(code, kind)
        rows.append(_calc_row(code, name, bkey, s))

    gold_s = load_gold_spot().loc["2015-01-01":]
    rows.append(_calc_row("XAU", "实物黄金(现货参考)", "physical_gold", gold_s))
    return pd.DataFrame(rows)


def _calc_row(code: str, name: str, bkey: str, s: pd.Series) -> dict:
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0
    mdd = (s / s.cummax() - 1.0).min() * 100.0
    vol = s.pct_change().dropna().std() * np.sqrt(252) * 100.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    h360 = s.tail(360).max()
    dd360 = (s.iloc[-1] / h360 - 1.0) * 100.0
    ma250 = s.tail(250).mean()
    bias250 = (s.iloc[-1] / ma250 - 1.0) * 100.0 if ma250 > 0 else 0.0

    bb_mid = s.rolling(20).mean().iloc[-1]
    bb_std = s.rolling(20).std().iloc[-1]
    bb_up = bb_mid + 2 * bb_std
    bb_dn = bb_mid - 2 * bb_std
    pct_b = ((s.iloc[-1] - bb_dn) / (bb_up - bb_dn) * 100.0) if (bb_up > bb_dn) else 50.0

    b = BUCKETS[bkey]
    return {
        "code": code,
        "name": name,
        "bucket_key": bkey,
        "bucket_label": f"{b.bucket_id}·{b.name}",
        "color": b.color,
        "years": round(years, 1),
        "latest_date": s.index[-1].strftime("%Y-%m-%d"),
        "cagr": round(cagr, 1),
        "mdd": round(mdd, 1),
        "vol": round(vol, 1),
        "calmar": round(calmar, 2),
        "dd360": round(dd360, 1),
        "bias250": round(bias250, 1),
        "pct_b": round(pct_b, 1),
    }


def build_alloc_fig() -> go.Figure:
    ordered_keys = [
        "cash_daily",
        "cash_bullet",
        "core",
        "growth_swing",
        "value_band",
        "golden_pit",
        "cycle",
        "physical_gold",
    ]
    labels = [f"{BUCKETS[k].bucket_id} · {BUCKETS[k].name}" for k in ordered_keys]
    vals = [BUCKETS[k].alloc_pct for k in ordered_keys]
    colors = [BUCKETS[k].color for k in ordered_keys]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        column_widths=[0.38, 0.62],
        horizontal_spacing=0.14,
        subplot_titles=("配置比例分布", "各分类资金占比 (%)"),
    )
    fig.add_trace(
        go.Pie(
            labels=labels,
            values=vals,
            hole=0.45,
            marker=dict(colors=colors, line=dict(color="#fff", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(size=12, color="#fff"),
            hovertemplate="<b>%{label}</b><br>占比: %{value}%<extra></extra>",
            sort=False,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=vals[::-1],
            y=labels[::-1],
            orientation="h",
            marker_color=colors[::-1],
            text=[f"{v}%" for v in vals[::-1]],
            textposition="outside",
            textfont=dict(size=12),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(automargin=True, tickfont=dict(size=12), row=1, col=2)
    fig.update_xaxes(range=[0, 42], title_text="配置比例 (%)", row=1, col=2)
    fig.update_layout(height=420, template="plotly_white", margin=dict(t=55, b=40, l=20, r=30), showlegend=False)
    return fig


def _assign_label_positions(df: pd.DataFrame) -> list[str]:
    """Greedily pick least-crowded textposition among 8 directions to prevent label overlap."""
    candidates = [
        ("top center", (0.0, 1.0)),
        ("bottom center", (0.0, -1.0)),
        ("middle right", (1.2, 0.0)),
        ("middle left", (-1.2, 0.0)),
        ("top right", (0.9, 0.85)),
        ("top left", (-0.9, 0.85)),
        ("bottom right", (0.9, -0.85)),
        ("bottom left", (-0.9, -0.85)),
    ]
    xs = df["mdd"].abs().to_numpy()
    ys = df["cagr"].to_numpy()
    x_span = max(float(xs.max() - xs.min()), 1.0)
    y_span = max(float(ys.max() - ys.min()), 1.0)
    placed: list[tuple[float, float]] = []
    out: list[str] = []

    for x, y in zip(xs, ys):
        nx, ny = (x - xs.min()) / x_span, (y - ys.min()) / y_span
        best_pos = "top center"
        best_score = -1.0
        for pos, (dx, dy) in candidates:
            lx, ly = nx + dx * 0.075, ny + dy * 0.065
            # Keep inside plot bounds
            if lx < -0.02 or lx > 1.02 or ly < -0.02 or ly > 1.05:
                continue
            min_d = min(
                [1.0]
                + [((lx - px) ** 2 + (ly - py) ** 2) ** 0.5 for px, py in placed]
                + [
                    ((lx - (ox - xs.min()) / x_span) ** 2 + (ly - (oy - ys.min()) / y_span) ** 2) ** 0.5
                    for ox, oy in zip(xs, ys)
                    if not (ox == x and oy == y)
                ]
            )
            if min_d > best_score:
                best_score = min_d
                best_pos = pos
        dx, dy = dict(candidates)[best_pos]
        placed.append((nx + dx * 0.075, ny + dy * 0.065))
        out.append(best_pos)
    return out


def build_risk_return_fig(df: pd.DataFrame) -> go.Figure:
    df = df.copy()
    df["text_pos"] = _assign_label_positions(df)
    fig = go.Figure()
    for bkey in ["core", "growth_swing", "value_band", "golden_pit", "cycle", "physical_gold"]:
        sub = df[df["bucket_key"] == bkey]
        if sub.empty:
            continue
        b = BUCKETS[bkey]
        fig.add_trace(
            go.Scatter(
                x=sub["mdd"].abs(),
                y=sub["cagr"],
                mode="markers+text",
                name=f"{b.bucket_id}·{b.name} ({b.alloc_pct}%)",
                text=sub["name"],
                textposition=sub["text_pos"].tolist(),
                textfont=dict(size=10),
                marker=dict(
                    size=np.clip(sub["vol"] * 0.42, 9, 24),
                    color=b.color,
                    opacity=0.88,
                    line=dict(color="#1e293b", width=1),
                ),
                customdata=np.stack([sub["code"], sub["years"], sub["vol"], sub["calmar"], sub["dd360"]], axis=1),
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "样本: %{customdata[1]}年 | CAGR: %{y:.1f}%<br>"
                    "最大回撤: -%{x:.1f}% | 波动率: %{customdata[2]:.1f}%<br>"
                    "Calmar: %{customdata[3]:.2f} | 当前360日回撤: %{customdata[4]:.1f}%<extra></extra>"
                ),
            )
        )
    fig.add_hline(y=10.0, line_dash="dot", line_color="#94a3b8", annotation_text="10% 年化线", annotation_position="top left")
    fig.add_vline(x=35.0, line_dash="dot", line_color="#94a3b8", annotation_text="35% 回撤警戒线", annotation_position="top right")
    fig.update_layout(
        title="30 只自选标的 + 实物黄金：后复权年化收益 vs 最大回撤（气泡大小 = 年化波动率）",
        xaxis_title="历史最大回撤幅度（%，越往右回撤越深）",
        yaxis_title="后复权年化收益率 CAGR (%)",
        xaxis=dict(range=[0, 92]),
        yaxis=dict(range=[-16, 46]),
        height=740,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(size=11)),
        margin=dict(t=65, b=110, l=60, r=30),
    )
    return fig


def build_position_fig(df: pd.DataFrame) -> go.Figure:
    sub = df.sort_values("dd360")
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.10,
        subplot_titles=("距 360 日高点回撤 (%)", "布林带 %B（<10% 贴下轨 / >90% 贴上轨）"),
    )
    fig.add_trace(
        go.Bar(
            x=sub["dd360"],
            y=sub["name"],
            orientation="h",
            marker_color=sub["color"],
            text=[f"{v:.1f}%" for v in sub["dd360"]],
            textposition="outside",
            textfont=dict(size=10),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=sub["pct_b"],
            y=sub["name"],
            orientation="h",
            marker_color=sub["color"],
            text=[f"{v:.0f}%" for v in sub["pct_b"]],
            textposition="outside",
            textfont=dict(size=10),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=-30.0, line_dash="dash", line_color="#dc2626", row=1, col=1)
    fig.add_vline(x=20.0, line_dash="dash", line_color="#16a34a", row=1, col=2)
    fig.add_vline(x=80.0, line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig.update_yaxes(automargin=True, tickfont=dict(size=11), row=1, col=1)
    fig.update_xaxes(range=[-96, 12], row=1, col=1)
    fig.update_xaxes(range=[-25, 130], row=1, col=2)
    fig.update_layout(height=960, template="plotly_white", margin=dict(t=55, b=40, l=120, r=30))
    return fig


def main() -> None:
    df = compute_asset_rows()
    fig_alloc = build_alloc_fig()
    fig_rr = build_risk_return_fig(df)
    fig_pos = build_position_fig(df)

    # Playbook cards HTML
    cards_html = []
    for k in ["cash_daily", "cash_bullet", "core", "growth_swing", "value_band", "golden_pit", "cycle", "physical_gold"]:
        b = BUCKETS[k]
        members = df[df["bucket_key"] == k]["name"].tolist()
        member_str = "、".join(members) if members else ("货币基金 / 活期理财" if k == "cash_daily" else "短债基金 / 国债逆回购 / 货基")
        cards_html.append(
            f"""
            <div class="playbook-card" style="border-left: 5px solid {b.color};">
              <div class="card-head">
                <span class="badge" style="background:{b.color};">{b.bucket_id} · {b.name}</span>
                <span class="alloc">家庭现金占比：<b>{b.alloc_pct}%</b></span>
              </div>
              <p><b>定位与标的</b>：{b.role}<br><span class="members">包含：{member_str}</span></p>
              <p><b>买入时机标准</b>：{b.buy_rule}</p>
              <p><b>卖出/减仓时机标准</b>：{b.sell_rule}</p>
              <p><b>风控铁律</b>：{b.risk_rule}</p>
            </div>
            """
        )

    # Latest deep-drawdown watchlist (dd360 <= -20%)
    deep = df[df["dd360"] <= -20.0].sort_values("dd360")
    deep_rows = "".join(
        f"<tr><td>{r['name']} ({r['code']})</td><td>{r['bucket_label']}</td><td>{r['dd360']}%</td><td>{r['bias250']}%</td><td>{r['pct_b']}%</td><td>{r['cagr']}% / {r['mdd']}%</td></tr>"
        for _, r in deep.iterrows()
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>家庭资产配置与 6 大类标的投资操作手册（截止 2026-12-10）</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; max-width: 1100px; margin: 20px auto; padding: 0 18px; color: #1e293b; line-height: 1.65; background: #fcfcfd; }}
  h1, h2 {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }}
  .summary-box {{ background: #f1f5f9; border-radius: 10px; padding: 14px 20px; margin: 16px 0; }}
  .playbook-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin: 12px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .badge {{ color: #fff; font-weight: 600; padding: 3px 10px; border-radius: 6px; font-size: 14px; }}
  .alloc {{ font-size: 15px; color: #0f172a; }}
  .members {{ color: #475569; font-size: 13.5px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13.5px; background: #fff; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f8fafc; }}
</style>
</head>
<body>
<h1>家庭资产配置与 6 大类标的投资操作手册</h1>
<div class="summary-box">
  <b>数据基准</b>：全部 30 只自选标的基于 <code>historical_data/hfq/</code> 后复权日线（截止 <b>2026-12-10</b>），实物黄金参考现货历史波动。<br>
  <b>核心结构</b>：家庭可用现金 100% = <b>20% 现金安全垫</b>（8% 日常应急 + 12% 预留抄底子弹） + <b>70% 六类权益/商品配置</b> + <b>10% 实物黄金极端避险</b>。<br>
  <b>常态现金流优势</b>：因第 4 类（4%）与第 5 类（10%）在非底部周期通常空仓或低仓，闲置资金平时同步存于货基/短债，实际常态可动用安全垫约 <b>20%~30%</b>。
</div>

<h2>一、家庭可用现金 100% 资产配置方案</h2>
{fig_alloc.to_html(full_html=False, include_plotlyjs="cdn")}

<h2>二、30 只自选标的 + 实物黄金：风险收益定位图（后复权实测）</h2>
{fig_rr.to_html(full_html=False, include_plotlyjs=False)}

<h2>三、每一类的操作说明与买卖时机判断标准</h2>
{''.join(cards_html)}

<h2>四、当前（2026-12-10）标的回撤与布林带位置雷达</h2>
{fig_pos.to_html(full_html=False, include_plotlyjs=False)}

<h3>当前处于深回撤区（距 360 日高点 ≤ -20%）的标的列表</h3>
<table>
  <tr><th>标的</th><th>所属操作类</th><th>360日回撤</th><th>偏离MA250</th><th>BB(20,2) %B</th><th>历史 CAGR / 最大回撤</th></tr>
  {deep_rows}
</table>

<p style="color:#64748b; font-size:12.5px; margin-top:28px;">免责声明：本报告基于历史后复权数据统计生成，仅作个人投资研究与纪律管理参考，不构成任何投资建议。</p>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated {OUT_HTML} ({len(df)} assets)")
    print("Deep drawdown assets (dd360 <= -20%):")
    print(deep[["name", "code", "bucket_label", "dd360", "pct_b"]].to_string(index=False))


if __name__ == "__main__":
    main()
