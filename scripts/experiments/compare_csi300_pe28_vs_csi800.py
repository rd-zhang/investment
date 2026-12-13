#!/usr/bin/env python3
"""Compare 2015-present performance of:
1. CSI 300 10Y PE 20%/80% ("28 rule")
2. CSI 800 Monthly MA50 / PE<12 buy & PE>=18 sell
3. Upgraded hybrid (MA50 starter + 10Y PE<=20% full / PE>=75% + MA20 stagnation exit)
"""

from __future__ import annotations

from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
OUT_HTML = ROOT / "report" / "experiments" / "csi300_pe28_vs_csi800_report.html"


def load_index_with_pe(sina_sym: str, lg_name: str, start: str = "2006-01-01") -> pd.DataFrame:
    px = ak.stock_zh_index_daily(symbol=sina_sym)
    px["date"] = pd.to_datetime(px["date"])
    px = px[["date", "close"]].rename(columns={"close": "close"}).sort_values("date")

    pe = ak.stock_index_pe_lg(symbol=lg_name)
    pe["date"] = pd.to_datetime(pe["日期"])
    pe_col = "滚动市盈率" if "滚动市盈率" in pe.columns else pe.columns[2]
    pe = pe[["date", pe_col]].rename(columns={pe_col: "pe"}).sort_values("date")
    pe["pe"] = pd.to_numeric(pe["pe"], errors="coerce")

    df = pd.merge_asof(px, pe.dropna(), on="date", direction="backward")
    df = df[df["date"] >= pd.Timestamp(start)].dropna().reset_index(drop=True)
    # 10-year (~2430 trading days) rolling PE percentile
    df["pe_pct10"] = (
        df["pe"]
        .rolling(2430, min_periods=240)
        .apply(lambda w: (w <= w.iloc[-1]).mean() * 100.0, raw=False)
    )
    return df.set_index("date")


def stats_from_eq(eq: pd.Series) -> dict:
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    tot = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
    cagr = ((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
    mdd = (eq / eq.cummax() - 1.0).min() * 100.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {"total_pct": round(tot, 2), "cagr_pct": round(cagr, 2), "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2)}


def backtest_pe28(df: pd.DataFrame, buy_pct: float = 20.0, sell_pct: float = 80.0, cash_rate: float = 0.02) -> tuple[pd.Series, list[dict]]:
    pos = 0.0
    eq = [1.0]
    trades: list[dict] = []
    entry_eq, entry_dt = 1.0, None
    for i in range(1, len(df)):
        p_prev = df["pe_pct10"].iloc[i - 1]
        ret = df["close"].iloc[i] / df["close"].iloc[i - 1] - 1.0
        if pos == 0.0 and p_prev <= buy_pct:
            pos = 1.0
            entry_eq, entry_dt = eq[-1], df.index[i]
        elif pos > 0.0 and p_prev >= sell_pct:
            pos = 0.0
            trades.append({"entry": entry_dt.strftime("%Y-%m-%d"), "exit": df.index[i].strftime("%Y-%m-%d"), "ret_pct": round((eq[-1] / entry_eq - 1.0) * 100.0, 2)})
        eq.append(eq[-1] * (1.0 + (ret if pos > 0 else cash_rate / 252.0)))
    return pd.Series(eq, index=df.index), trades


def backtest_csi800_ma50(df: pd.DataFrame, cash_rate: float = 0.02) -> tuple[pd.Series, list[dict]]:
    m_close = df["close"].resample("ME").last()
    m_ma50 = m_close.rolling(50, min_periods=30).mean().shift(1)
    ma50_daily = m_ma50.reindex(df.index, method="ffill")
    ma20 = df["close"].rolling(20).mean()
    bb_up = ma20 + 2 * df["close"].rolling(20).std()

    pos = 0.0
    eq = [1.0]
    trades: list[dict] = []
    entry_eq, entry_dt = 1.0, None
    for i in range(1, len(df)):
        c_prev = df["close"].iloc[i - 1]
        pe_prev = df["pe"].iloc[i - 1]
        ma50_prev = ma50_daily.iloc[i - 1]
        ret = df["close"].iloc[i] / c_prev - 1.0
        if pos == 0.0 and ((not pd.isna(ma50_prev) and c_prev < ma50_prev) or pe_prev < 12.0):
            pos = 1.0
            entry_eq, entry_dt = eq[-1], df.index[i]
        elif pos > 0.0 and (pe_prev >= 18.0 or (c_prev > bb_up.iloc[i - 1] and df["close"].iloc[i] < ma20.iloc[i - 1])):
            pos = 0.0
            trades.append({"entry": entry_dt.strftime("%Y-%m-%d"), "exit": df.index[i].strftime("%Y-%m-%d"), "ret_pct": round((eq[-1] / entry_eq - 1.0) * 100.0, 2)})
        eq.append(eq[-1] * (1.0 + pos * ret + (1.0 - pos) * (cash_rate / 252.0)))
    return pd.Series(eq, index=df.index), trades


def backtest_csi800_upgraded(df: pd.DataFrame, cash_rate: float = 0.02) -> tuple[pd.Series, list[dict]]:
    """Staged entry (0.4 on MA50 break & PE%<=35, 1.0 on PE%<=20) + right-side exit (PE%>=75 & close<MA20)."""
    m_close = df["close"].resample("ME").last()
    m_ma50 = m_close.rolling(50, min_periods=30).mean().shift(1)
    ma50_daily = m_ma50.reindex(df.index, method="ffill")
    ma20 = df["close"].rolling(20).mean()

    pos = 0.0
    eq = [1.0]
    trades: list[dict] = []
    entry_eq, entry_dt = 1.0, None
    for i in range(1, len(df)):
        c_prev = df["close"].iloc[i - 1]
        pe_pct = df["pe_pct10"].iloc[i - 1]
        ma50_prev = ma50_daily.iloc[i - 1]
        ret = df["close"].iloc[i] / c_prev - 1.0
        if pos < 1.0 and pe_pct <= 20.0:
            if pos == 0.0:
                entry_eq, entry_dt = eq[-1], df.index[i]
            pos = 1.0
        elif pos == 0.0 and (not pd.isna(ma50_prev) and c_prev < ma50_prev and pe_pct <= 35.0):
            pos = 0.4
            entry_eq, entry_dt = eq[-1], df.index[i]
        elif pos > 0.0 and pe_pct >= 75.0 and c_prev < ma20.iloc[i - 1]:
            pos = 0.0
            trades.append({"entry": entry_dt.strftime("%Y-%m-%d"), "exit": df.index[i].strftime("%Y-%m-%d"), "ret_pct": round((eq[-1] / entry_eq - 1.0) * 100.0, 2)})
        eq.append(eq[-1] * (1.0 + pos * ret + (1.0 - pos) * (cash_rate / 252.0)))
    return pd.Series(eq, index=df.index), trades


def main() -> None:
    df300 = load_index_with_pe("sh000300", "沪深300").loc["2015-01-01":]
    df800 = load_index_with_pe("sh000906", "中证800").loc["2015-01-01":]

    bh300 = df300["close"] / df300["close"].iloc[0]
    bh800 = df800["close"] / df800["close"].iloc[0]
    eq_pe28, tr_pe28 = backtest_pe28(df300)
    eq_800_raw, tr_800_raw = backtest_csi800_ma50(df800)
    eq_800_upg, tr_800_upg = backtest_csi800_upgraded(df800)

    rows = [
        ("沪深300 买入持有", stats_from_eq(bh300), "—"),
        ("沪深300 PE 28交易法 (≤20%买/≥80%卖)", stats_from_eq(eq_pe28), len(tr_pe28)),
        ("中证800 买入持有", stats_from_eq(bh800), "—"),
        ("中证800 原始规则 (破MA50或PE<12买/PE≥18卖)", stats_from_eq(eq_800_raw), len(tr_800_raw)),
        ("中证800 改进版 (MA50底仓+PE≤20%满仓/≥75%破MA20卖)", stats_from_eq(eq_800_upg), len(tr_800_upg)),
    ]
    for name, st, n in rows:
        print(f"{name:48s} CAGR={st['cagr_pct']:5.2f}%  MDD={st['mdd_pct']:6.2f}%  Calmar={st['calmar']:.2f}  closed={n}")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("2015至今策略净值对比", "沪深300 vs 中证800 近10年PE分位数 (%)"))
    for name, eq, color in [
        ("沪深300 买入持有", bh300, "#94a3b8"),
        ("沪深300 28交易法", eq_pe28, "#2563eb"),
        ("中证800 原始规则", eq_800_raw, "#f59e0b"),
        ("中证800 改进版", eq_800_upg, "#dc2626"),
    ]:
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=name, line=dict(color=color, width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df300.index, y=df300["pe_pct10"], name="沪深300 PE分位", line=dict(color="#2563eb", width=1.4)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df800.index, y=df800["pe_pct10"], name="中证800 PE分位", line=dict(color="#dc2626", width=1.4)), row=2, col=1)
    fig.add_hline(y=20, line_dash="dash", line_color="#16a34a", row=2, col=1)
    fig.add_hline(y=80, line_dash="dash", line_color="#dc2626", row=2, col=1)
    fig.update_layout(height=700, template="plotly_white", hovermode="x unified")

    table_rows = "".join(
        f"<tr><td>{n}</td><td>{s['total_pct']}%</td><td>{s['cagr_pct']}%</td><td>{s['mdd_pct']}%</td><td>{s['calmar']}</td><td>{cnt}</td></tr>"
        for n, s, cnt in rows
    )
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>沪深300 28交易法 vs 中证800 MA50+估值 实测对比</title>
<style>body{{font-family:-apple-system,sans-serif;max-width:1100px;margin:20px auto;padding:0 18px;}}table{{border-collapse:collapse;width:100%;}}th,td{{border:1px solid #cbd5e1;padding:8px;text-align:right;}}th:first-child,td:first-child{{text-align:left;}}</style>
</head><body><h1>2015 年至今：沪深300「28交易法」 vs 中证800「MA50+PE估值」对比</h1>
<table><tr><th>策略</th><th>总收益</th><th>年化CAGR</th><th>最大回撤</th><th>Calmar</th><th>完整轮次</th></tr>{table_rows}</table>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}</body></html>"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Saved {OUT_HTML}")


if __name__ == "__main__":
    main()
