#!/usr/bin/env python3
"""Empirical analysis & charts for:
1. CSI 300 (and SSE) vs China Treasury Index / ETF / 10Y Yield
2. ChiNext Index / CSI Dividend Index ratio & forward mean-reversion stats
3. CSI Dividend (price & total return) post-2016 log-linear channel (7% check) & Bollinger Bands
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "historical_data"
OUT_DIR = ROOT / "report" / "experiments"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_csv(fname: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / fname, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"])
    return df.sort_values("date").reset_index(drop=True)


def calc_metrics(s: pd.Series) -> dict:
    s = s.dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    total_ret = (s.iloc[-1] / s.iloc[0] - 1.0) * 100.0
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0
    dd = s / s.cummax() - 1.0
    mdd = dd.min() * 100.0
    vol = s.pct_change().dropna().std() * np.sqrt(252) * 100.0
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "start": s.index[0].strftime("%Y-%m-%d"),
        "end": s.index[-1].strftime("%Y-%m-%d"),
        "years": round(years, 2),
        "total_ret_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "mdd_pct": round(mdd, 2),
        "vol_pct": round(vol, 2),
        "calmar": round(calmar, 2),
    }


def yearly_rebalance_equity(s1: pd.Series, s2: pd.Series, w1: float = 0.5) -> pd.Series:
    df = pd.concat([s1.rename("a"), s2.rename("b")], axis=1).dropna()
    ret = df.pct_change().fillna(0.0)
    val1, val2 = w1, 1.0 - w1
    vals = []
    prev_y = df.index[0].year
    for dt, row in ret.iterrows():
        val1 *= 1.0 + row["a"]
        val2 *= 1.0 + row["b"]
        tot = val1 + val2
        if dt.year != prev_y:
            val1, val2 = tot * w1, tot * (1.0 - w1)
            prev_y = dt.year
        vals.append(tot)
    return pd.Series(vals, index=df.index)


def analyze_csi300_vs_bond() -> tuple[dict, go.Figure]:
    hs300 = load_csv("csi300_full.csv").set_index("date")["收盘"]
    sse = load_csv("sse_composite_full.csv").set_index("date")["收盘"]
    gz_idx = load_csv("china_treasury_index_full.csv").set_index("date")["收盘"]
    gz_etf = load_csv("china_treasury_etf_full.csv").set_index("date")["收盘"]
    yields = load_csv("china_treasury_yields.csv").set_index("date")["10年"]

    df = pd.concat(
        [hs300.rename("hs300"), sse.rename("sse"), gz_idx.rename("gz_idx"), yields.rename("y10")],
        axis=1,
    ).dropna(subset=["hs300", "gz_idx"])
    df["hs300_norm"] = df["hs300"] / df["hs300"].iloc[0]
    df["sse_norm"] = df["sse"] / df["sse"].iloc[0]
    df["gz_norm"] = df["gz_idx"] / df["gz_idx"].iloc[0]
    df["ratio"] = df["hs300_norm"] / df["gz_norm"]
    df["bal_50_50"] = yearly_rebalance_equity(df["hs300"], df["gz_idx"], 0.50)
    df["bal_30_70"] = yearly_rebalance_equity(df["hs300"], df["gz_idx"], 0.30)

    df_etf = pd.concat([hs300.rename("hs300"), gz_etf.rename("gz_etf")], axis=1).dropna()
    df_etf["hs300_norm"] = df_etf["hs300"] / df_etf["hs300"].iloc[0]
    df_etf["etf_norm"] = df_etf["gz_etf"] / df_etf["gz_etf"].iloc[0]

    stats = {
        "hs300": calc_metrics(df["hs300_norm"]),
        "sse": calc_metrics(df["sse_norm"]),
        "gz_idx": calc_metrics(df["gz_norm"]),
        "bal_50_50": calc_metrics(df["bal_50_50"]),
        "bal_30_70": calc_metrics(df["bal_30_70"]),
        "gz_etf_since_2013": calc_metrics(df_etf["etf_norm"]),
        "hs300_since_2013": calc_metrics(df_etf["hs300_norm"]),
        "latest_y10": round(float(df["y10"].dropna().iloc[-1]), 3),
        "latest_ratio": round(float(df["ratio"].iloc[-1]), 3),
        "ratio_pct_rank": round(float((df["ratio"] <= df["ratio"].iloc[-1]).mean() * 100.0), 1),
    }

    # Matplotlib PNG
    fig_mpl, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]})
    ax1.plot(df.index, df["hs300_norm"], label=f"沪深300 (年化 {stats['hs300']['cagr_pct']}%, 回撤 {stats['hs300']['mdd_pct']}%)", color="#d62728", lw=1.6)
    ax1.plot(df.index, df["gz_norm"], label=f"上证国债指数 (年化 {stats['gz_idx']['cagr_pct']}%, 回撤 {stats['gz_idx']['mdd_pct']}%)", color="#1f77b4", lw=1.8)
    ax1.plot(df.index, df["bal_50_50"], label=f"50/50年度再平衡 (年化 {stats['bal_50_50']['cagr_pct']}%, 回撤 {stats['bal_50_50']['mdd_pct']}%)", color="#2ca02c", lw=1.5, ls="--")
    ax1.set_title("1. 历史沪深300指数 vs 上证国债指数 (2003-01-02 至 2026-12-07，净值归一化)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("归一化净值 (起点=1.0)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.plot(df.index, df["ratio"], color="#9467bd", lw=1.4, label="沪深300 / 国债指数 比值")
    ax2.axhline(df["ratio"].median(), color="gray", ls=":", lw=1, label=f"中位数 {df['ratio'].median():.2f}")
    ax2.set_ylabel("股债相对强弱比值", color="#9467bd")
    ax2_r = ax2.twinx()
    ax2_r.plot(df.index, df["y10"], color="#ff7f0e", lw=1.1, alpha=0.75, label="中国10Y国债收益率(%)")
    ax2_r.set_ylabel("10Y国债收益率 (%)", color="#ff7f0e")
    ax2.grid(alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    fig_mpl.tight_layout()
    fig_mpl.savefig(OUT_DIR / "csi300_vs_china_treasury.png", dpi=160)
    plt.close(fig_mpl)

    # Plotly HTML figure
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=("沪深300 vs 上证国债指数 vs 50/50年度再平衡（起点=1.0）", "沪深300/国债相对强弱比值 & 中国10Y国债收益率"),
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["hs300_norm"], name="沪深300", line=dict(color="#d62728", width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["gz_norm"], name="上证国债指数", line=dict(color="#1f77b4", width=2.0)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["bal_50_50"], name="50/50再平衡", line=dict(color="#2ca02c", width=1.6, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ratio"], name="沪深300/国债比值", line=dict(color="#9467bd", width=1.5)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["y10"], name="10Y国债收益率(%)", line=dict(color="#ff7f0e", width=1.3), opacity=0.8), row=2, col=1, secondary_y=True)
    fig.update_layout(height=680, template="plotly_white", hovermode="x unified", margin=dict(t=60, b=40))
    return stats, fig


def analyze_chinext_vs_dividend() -> tuple[dict, go.Figure]:
    cyb = load_csv("chinext_full.csv").set_index("date")["收盘"]
    div = load_csv("csi_dividend_full.csv").set_index("date")["收盘"]
    div_tr = load_csv("csi_dividend_tr_full.csv").set_index("date")["收盘"]

    df = pd.concat([cyb.rename("cyb"), div.rename("div"), div_tr.rename("div_tr")], axis=1).dropna()
    df["cyb_norm"] = df["cyb"] / df["cyb"].iloc[0]
    df["div_norm"] = df["div"] / df["div"].iloc[0]
    df["div_tr_norm"] = df["div_tr"] / df["div_tr"].iloc[0]
    df["ratio"] = df["cyb"] / df["div"]

    q20 = float(df["ratio"].quantile(0.20))
    q50 = float(df["ratio"].quantile(0.50))
    q80 = float(df["ratio"].quantile(0.80))
    cur = float(df["ratio"].iloc[-1])
    pct_rank = float((df["ratio"] <= cur).mean() * 100.0)

    # Forward 252d (1Y) & 504d (2Y) excess return: CYB - Dividend(price) & CYB - Dividend(TR)
    df["cyb_fwd_1y"] = df["cyb"].shift(-252) / df["cyb"] - 1.0
    df["div_fwd_1y"] = df["div"].shift(-252) / df["div"] - 1.0
    df["div_tr_fwd_1y"] = df["div_tr"].shift(-252) / df["div_tr"] - 1.0
    df["excess_1y_price"] = (df["cyb_fwd_1y"] - df["div_fwd_1y"]) * 100.0
    df["excess_1y_tr"] = (df["cyb_fwd_1y"] - df["div_tr_fwd_1y"]) * 100.0

    low_mask = df["ratio"] <= q20
    high_mask = df["ratio"] >= q80
    stats = {
        "cyb": calc_metrics(df["cyb_norm"]),
        "div": calc_metrics(df["div_norm"]),
        "div_tr": calc_metrics(df["div_tr_norm"]),
        "ratio_min": round(float(df["ratio"].min()), 4),
        "ratio_min_date": df["ratio"].idxmin().strftime("%Y-%m-%d"),
        "ratio_max": round(float(df["ratio"].max()), 4),
        "ratio_max_date": df["ratio"].idxmax().strftime("%Y-%m-%d"),
        "q20": round(q20, 4),
        "q50": round(q50, 4),
        "q80": round(q80, 4),
        "current": round(cur, 4),
        "pct_rank": round(pct_rank, 1),
        "low_q20_cyb_excess_1y_price_avg": round(float(df.loc[low_mask, "excess_1y_price"].mean()), 2),
        "low_q20_cyb_excess_1y_tr_avg": round(float(df.loc[low_mask, "excess_1y_tr"].mean()), 2),
        "low_q20_cyb_win_rate_tr": round(float((df.loc[low_mask, "excess_1y_tr"].dropna() > 0).mean() * 100.0), 1),
        "high_q80_cyb_excess_1y_price_avg": round(float(df.loc[high_mask, "excess_1y_price"].mean()), 2),
        "high_q80_cyb_excess_1y_tr_avg": round(float(df.loc[high_mask, "excess_1y_tr"].mean()), 2),
        "high_q80_cyb_win_rate_tr": round(float((df.loc[high_mask, "excess_1y_tr"].dropna() > 0).mean() * 100.0), 1),
    }

    fig_mpl, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.3]})
    ax1.plot(df.index, df["cyb_norm"], label=f"创业板指 (年化 {stats['cyb']['cagr_pct']}%)", color="#e377c2", lw=1.5)
    ax1.plot(df.index, df["div_norm"], label=f"中证红利价格 (年化 {stats['div']['cagr_pct']}%)", color="#1f77b4", lw=1.5)
    ax1.plot(df.index, df["div_tr_norm"], label=f"中证红利全收益 (年化 {stats['div_tr']['cagr_pct']}%)", color="#ff7f0e", lw=1.5, ls="--")
    ax1.set_title("2. 创业板指 vs 中证红利指数 (2010-06-01 至 2026-12-07)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("归一化净值 (起点=1.0)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.plot(df.index, df["ratio"], color="#2ca02c", lw=1.6, label=f"创业板指 / 中证红利比值 (当前 {cur:.3f}, {pct_rank:.1f}%分位)")
    ax2.axhline(q80, color="#d62728", ls="--", lw=1.2, label=f"80%分位 ({q80:.3f})")
    ax2.axhline(q50, color="gray", ls=":", lw=1.2, label=f"中位数 ({q50:.3f})")
    ax2.axhline(q20, color="#1f77b4", ls="--", lw=1.2, label=f"20%分位 ({q20:.3f})")
    ax2.fill_between(df.index, q20, q80, color="#2ca02c", alpha=0.07)
    ax2.set_ylabel("创业板指 / 中证红利")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=9)
    fig_mpl.tight_layout()
    fig_mpl.savefig(OUT_DIR / "chinext_vs_csi_dividend_ratio.png", dpi=160)
    plt.close(fig_mpl)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.48, 0.52],
        subplot_titles=("创业板指 vs 中证红利（价格 / 全收益）归一化走势", f"创业板指 / 中证红利比值（当前 {cur:.3f}，历史 {pct_rank:.1f}% 分位）"),
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["cyb_norm"], name="创业板指", line=dict(color="#e377c2", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["div_norm"], name="中证红利(价格)", line=dict(color="#1f77b4", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["div_tr_norm"], name="中证红利(全收益)", line=dict(color="#ff7f0e", width=1.6, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ratio"], name="创业板/红利比值", line=dict(color="#2ca02c", width=1.8)), row=2, col=1)
    fig.add_hline(y=q80, line_dash="dash", line_color="#d62728", annotation_text=f"80%分位 {q80:.3f}", row=2, col=1)
    fig.add_hline(y=q50, line_dash="dot", line_color="gray", annotation_text=f"中位数 {q50:.3f}", row=2, col=1)
    fig.add_hline(y=q20, line_dash="dash", line_color="#1f77b4", annotation_text=f"20%分位 {q20:.3f}", row=2, col=1)
    fig.update_layout(height=680, template="plotly_white", hovermode="x unified", margin=dict(t=60, b=40))
    return stats, fig


def _fit_log_channel(s: pd.Series) -> dict:
    t = (s.index - s.index[0]).days / 365.25
    y = np.log(s.values)
    slope, intercept = np.polyfit(t, y, 1)
    y_hat = intercept + slope * t
    resid = y - y_hat
    sigma = float(np.std(resid))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fit_cagr = (np.exp(slope) - 1.0) * 100.0
    mid = pd.Series(np.exp(y_hat), index=s.index)
    upper1 = pd.Series(np.exp(y_hat + sigma), index=s.index)
    lower1 = pd.Series(np.exp(y_hat - sigma), index=s.index)
    upper2 = pd.Series(np.exp(y_hat + 2 * sigma), index=s.index)
    lower2 = pd.Series(np.exp(y_hat - 2 * sigma), index=s.index)
    ref_7pct = pd.Series(np.exp(intercept) * (1.07 ** t), index=s.index)
    z_latest = float(resid[-1] / sigma) if sigma > 0 else 0.0
    return {
        "fit_cagr_pct": round(float(fit_cagr), 2),
        "r2": round(r2, 3),
        "sigma_pct": round((np.exp(sigma) - 1.0) * 100.0, 2),
        "z_latest": round(z_latest, 2),
        "mid": mid,
        "upper1": upper1,
        "lower1": lower1,
        "upper2": upper2,
        "lower2": lower2,
        "ref_7pct": ref_7pct,
    }


def analyze_csi_dividend_2016() -> tuple[dict, go.Figure]:
    div = load_csv("csi_dividend_full.csv").set_index("date")["收盘"]
    div_tr = load_csv("csi_dividend_tr_full.csv").set_index("date")["收盘"]

    s_p = div.loc["2016-01-01":]
    s_tr = div_tr.loc["2016-01-01":]
    ch_p = _fit_log_channel(s_p)
    ch_tr = _fit_log_channel(s_tr)

    # Bollinger Bands (20-day, 2 std) on price index
    bb_mid = s_p.rolling(20).mean()
    bb_std = s_p.rolling(20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_dn = bb_mid - 2 * bb_std
    pct_b = (s_p - bb_dn) / (bb_up - bb_dn)

    # Also 60-day Bollinger Bands for medium-term view
    bb60_mid = s_p.rolling(60).mean()
    bb60_std = s_p.rolling(60).std()
    bb60_up = bb60_mid + 2 * bb60_std
    bb60_dn = bb60_mid - 2 * bb60_std

    stats = {
        "price_metrics": calc_metrics(s_p),
        "tr_metrics": calc_metrics(s_tr),
        "price_channel_cagr": ch_p["fit_cagr_pct"],
        "price_channel_r2": ch_p["r2"],
        "price_channel_z_latest": ch_p["z_latest"],
        "tr_channel_cagr": ch_tr["fit_cagr_pct"],
        "tr_channel_r2": ch_tr["r2"],
        "tr_channel_z_latest": ch_tr["z_latest"],
        "latest_date": s_p.index[-1].strftime("%Y-%m-%d"),
        "latest_close": round(float(s_p.iloc[-1]), 2),
        "bb20_mid": round(float(bb_mid.iloc[-1]), 2),
        "bb20_up": round(float(bb_up.iloc[-1]), 2),
        "bb20_dn": round(float(bb_dn.iloc[-1]), 2),
        "bb20_pct_b": round(float(pct_b.iloc[-1]) * 100.0, 1),
        "bb60_mid": round(float(bb60_mid.iloc[-1]), 2),
        "bb60_up": round(float(bb60_up.iloc[-1]), 2),
        "bb60_dn": round(float(bb60_dn.iloc[-1]), 2),
    }

    # Matplotlib PNG (3 panels)
    fig_mpl, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(13, 11.5))
    ax1.plot(s_p.index, s_p, color="#1f77b4", lw=1.4, label="中证红利价格指数 (000922)")
    ax1.plot(s_p.index, ch_p["mid"], color="#d62728", lw=1.6, label=f"对数拟合中轴 (年化 {ch_p['fit_cagr_pct']}%, R²={ch_p['r2']})")
    ax1.plot(s_p.index, ch_p["upper1"], color="#d62728", lw=1.0, ls="--", label="±1σ 通道")
    ax1.plot(s_p.index, ch_p["lower1"], color="#d62728", lw=1.0, ls="--")
    ax1.plot(s_p.index, ch_p["ref_7pct"], color="#2ca02c", lw=1.4, ls=":", label="7.0% 年化参考线")
    ax1.set_yscale("log")
    ax1.set_title("3A. 2016至今中证红利价格指数 (000922) 上升通道拟合 vs 7%参考线", fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(s_tr.index, s_tr, color="#ff7f0e", lw=1.4, label="中证红利全收益指数 (H00922，含分红再投资)")
    ax2.plot(s_tr.index, ch_tr["mid"], color="#d62728", lw=1.6, label=f"对数拟合中轴 (年化 {ch_tr['fit_cagr_pct']}%, R²={ch_tr['r2']})")
    ax2.plot(s_tr.index, ch_tr["upper1"], color="#d62728", lw=1.0, ls="--", label="±1σ 通道")
    ax2.plot(s_tr.index, ch_tr["lower1"], color="#d62728", lw=1.0, ls="--")
    ax2.plot(s_tr.index, ch_tr["ref_7pct"], color="#2ca02c", lw=1.4, ls=":", label="7.0% 年化参考线")
    ax2.set_yscale("log")
    ax2.set_title("3B. 2016至今中证红利全收益指数 (H00922) 上升通道拟合 vs 7%参考线", fontsize=12, fontweight="bold")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=9)

    s_recent = s_p.loc["2024-01-01":]
    ax3.plot(s_recent.index, s_recent, color="#1f77b4", lw=1.5, label=f"收盘 ({stats['latest_close']})")
    ax3.plot(s_recent.index, bb_mid.loc["2024-01-01":], color="#ff7f0e", lw=1.2, label=f"BB(20,2) 中轨 ({stats['bb20_mid']})")
    ax3.plot(s_recent.index, bb_up.loc["2024-01-01":], color="#d62728", lw=1.0, ls="--", label=f"上轨 ({stats['bb20_up']})")
    ax3.plot(s_recent.index, bb_dn.loc["2024-01-01":], color="#2ca02c", lw=1.0, ls="--", label=f"下轨 ({stats['bb20_dn']})")
    ax3.fill_between(s_recent.index, bb_dn.loc["2024-01-01":], bb_up.loc["2024-01-01":], color="gray", alpha=0.12)
    ax3.set_title("3C. 中证红利指数 (000922) 布林带 BB(20, 2)（2024至今局部视图）", fontsize=12, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper left", fontsize=9)

    fig_mpl.tight_layout()
    fig_mpl.savefig(OUT_DIR / "csi_dividend_2016_channel_bollinger.png", dpi=160)
    plt.close(fig_mpl)

    # Plotly interactive figure
    fig = make_subplots(
        rows=3, cols=1, vertical_spacing=0.07,
        subplot_titles=(
            f"中证红利价格指数 (000922) 对数上升通道：拟合年化 {ch_p['fit_cagr_pct']}% (R²={ch_p['r2']})",
            f"中证红利全收益指数 (H00922) 对数上升通道：拟合年化 {ch_tr['fit_cagr_pct']}% (R²={ch_tr['r2']})",
            f"中证红利 (000922) 2016至今完整布林带 BB(20, 2)（当前 %B={stats['bb20_pct_b']}%）",
        ),
    )
    fig.add_trace(go.Scatter(x=s_p.index, y=s_p, name="000922 收盘", line=dict(color="#1f77b4", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=ch_p["mid"], name=f"拟合中轴 ({ch_p['fit_cagr_pct']}%)", line=dict(color="#d62728", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=ch_p["upper1"], name="价格 +1σ", line=dict(color="#d62728", width=1, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=ch_p["lower1"], name="价格 -1σ", line=dict(color="#d62728", width=1, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=ch_p["ref_7pct"], name="7%年化参考", line=dict(color="#2ca02c", width=1.4, dash="dot")), row=1, col=1)

    fig.add_trace(go.Scatter(x=s_tr.index, y=s_tr, name="H00922 全收益", line=dict(color="#ff7f0e", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=s_tr.index, y=ch_tr["mid"], name=f"全收益中轴 ({ch_tr['fit_cagr_pct']}%)", line=dict(color="#d62728", width=1.6)), row=2, col=1)
    fig.add_trace(go.Scatter(x=s_tr.index, y=ch_tr["upper1"], name="全收益 +1σ", line=dict(color="#d62728", width=1, dash="dash")), row=2, col=1)
    fig.add_trace(go.Scatter(x=s_tr.index, y=ch_tr["lower1"], name="全收益 -1σ", line=dict(color="#d62728", width=1, dash="dash")), row=2, col=1)
    fig.add_trace(go.Scatter(x=s_tr.index, y=ch_tr["ref_7pct"], name="7%年化参考(全收益)", line=dict(color="#2ca02c", width=1.4, dash="dot")), row=2, col=1)

    fig.add_trace(go.Scatter(x=s_p.index, y=bb_up, name="BB上轨(20,2)", line=dict(color="#d62728", width=1, dash="dash")), row=3, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=bb_dn, name="BB下轨(20,2)", line=dict(color="#2ca02c", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(150,150,150,0.12)"), row=3, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=bb_mid, name="BB中轨(MA20)", line=dict(color="#ff7f0e", width=1.2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=s_p.index, y=s_p, name="000922 收盘(BB)", line=dict(color="#1f77b4", width=1.4)), row=3, col=1)

    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_layout(height=980, template="plotly_white", hovermode="x unified", margin=dict(t=60, b=40))
    return stats, fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s1, f1 = analyze_csi300_vs_bond()
    s2, f2 = analyze_chinext_vs_dividend()
    s3, f3 = analyze_csi_dividend_2016()

    print("=== 1. 沪深300 vs 国债 ===")
    for k, v in s1.items():
        print(f"  {k}: {v}")
    print("\n=== 2. 创业板指 / 中证红利 比值 ===")
    for k, v in s2.items():
        print(f"  {k}: {v}")
    print("\n=== 3. 2016至今中证红利 7%通道与布林带 ===")
    for k, v in s3.items():
        print(f"  {k}: {v}")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>沪深300vs国债、创业板/红利比值、中证红利通道与布林带验证</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; max-width: 1200px; margin: 24px auto; padding: 0 20px; color: #222; line-height: 1.6; }}
  h1, h2 {{ border-bottom: 1px solid #eee; padding-bottom: 6px; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin: 14px 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
<h1>三项指数与债市实证研究报告（截止 2026-12-07）</h1>

<h2>一、历史沪深300指数 vs 国债</h2>
<div class="card">
  <table>
    <tr><th>资产/组合</th><th>区间</th><th>总收益</th><th>年化(CAGR)</th><th>最大回撤</th><th>年化波动率</th><th>Calmar</th></tr>
    <tr><td>沪深300 (000300)</td><td>{s1['hs300']['start']} ~ {s1['hs300']['end']}</td><td>{s1['hs300']['total_ret_pct']}%</td><td>{s1['hs300']['cagr_pct']}%</td><td>{s1['hs300']['mdd_pct']}%</td><td>{s1['hs300']['vol_pct']}%</td><td>{s1['hs300']['calmar']}</td></tr>
    <tr><td>上证国债指数 (000012)</td><td>{s1['gz_idx']['start']} ~ {s1['gz_idx']['end']}</td><td>{s1['gz_idx']['total_ret_pct']}%</td><td>{s1['gz_idx']['cagr_pct']}%</td><td>{s1['gz_idx']['mdd_pct']}%</td><td>{s1['gz_idx']['vol_pct']}%</td><td>{s1['gz_idx']['calmar']}</td></tr>
    <tr><td>50/50 年度再平衡</td><td>{s1['bal_50_50']['start']} ~ {s1['bal_50_50']['end']}</td><td>{s1['bal_50_50']['total_ret_pct']}%</td><td>{s1['bal_50_50']['cagr_pct']}%</td><td>{s1['bal_50_50']['mdd_pct']}%</td><td>{s1['bal_50_50']['vol_pct']}%</td><td>{s1['bal_50_50']['calmar']}</td></tr>
    <tr><td>30/70 年度再平衡</td><td>{s1['bal_30_70']['start']} ~ {s1['bal_30_70']['end']}</td><td>{s1['bal_30_70']['total_ret_pct']}%</td><td>{s1['bal_30_70']['cagr_pct']}%</td><td>{s1['bal_30_70']['mdd_pct']}%</td><td>{s1['bal_30_70']['vol_pct']}%</td><td>{s1['bal_30_70']['calmar']}</td></tr>
  </table>
  <p>最新 10 年期国债收益率：<b>{s1['latest_y10']}%</b>；沪深300/国债相对比值：<b>{s1['latest_ratio']}</b>（历史 <b>{s1['ratio_pct_rank']}%</b> 分位）。</p>
</div>
{f1.to_html(full_html=False, include_plotlyjs="cdn")}

<h2>二、创业板指与中证红利指数比值</h2>
<div class="card">
  <p>2010-06-01 以来比值范围：<b>{s2['ratio_min']}</b>（{s2['ratio_min_date']}）~ <b>{s2['ratio_max']}</b>（{s2['ratio_max_date']}）；20%/50%/80% 分位分别为 <b>{s2['q20']} / {s2['q50']} / {s2['q80']}</b>。当前比值 <b>{s2['current']}</b>（<b>{s2['pct_rank']}%</b> 分位）。</p>
  <p><b>均值回归统计</b>：当比值 ≤ 20% 分位时，未来 1 年创业板跑赢中证红利全收益均值 <b>{s2['low_q20_cyb_excess_1y_tr_avg']}%</b>（胜率 <b>{s2['low_q20_cyb_win_rate_tr']}%</b>）；当比值 ≥ 80% 分位时，未来 1 年创业板跑赢中证红利全收益均值 <b>{s2['high_q80_cyb_excess_1y_tr_avg']}%</b>（胜率 <b>{s2['high_q80_cyb_win_rate_tr']}%</b>）。</p>
</div>
{f2.to_html(full_html=False, include_plotlyjs=False)}

<h2>三、2016 年至今中证红利指数：7% 上升通道验证与布林带</h2>
<div class="card">
  <p><b>价格指数 (000922)</b>：拟合对数通道年化 <b>{s3['price_channel_cagr']}%</b>（R²={s3['price_channel_r2']}，区间实际 CAGR {s3['price_metrics']['cagr_pct']}%），当前偏离中轴 <b>{s3['price_channel_z_latest']}σ</b>。</p>
  <p><b>全收益指数 (H00922，含分红)</b>：拟合对数通道年化 <b>{s3['tr_channel_cagr']}%</b>（R²={s3['tr_channel_r2']}，区间实际 CAGR {s3['tr_metrics']['cagr_pct']}%），当前偏离中轴 <b>{s3['tr_channel_z_latest']}σ</b>。</p>
  <p><b>最新布林带 ({s3['latest_date']})</b>：收盘 <b>{s3['latest_close']}</b>；BB(20,2) 下轨/中轨/上轨 = <b>{s3['bb20_dn']} / {s3['bb20_mid']} / {s3['bb20_up']}</b>（%B = <b>{s3['bb20_pct_b']}%</b>）；BB(60,2) = <b>{s3['bb60_dn']} / {s3['bb60_mid']} / {s3['bb60_up']}</b>。</p>
</div>
{f3.to_html(full_html=False, include_plotlyjs=False)}
</body>
</html>
"""
    (OUT_DIR / "cn_index_bond_dividend_report.html").write_text(html, encoding="utf-8")
    print(f"\nSaved report & 3 PNGs to {OUT_DIR}")


if __name__ == "__main__":
    main()
