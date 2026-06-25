#!/usr/bin/env python3
"""Compare relaxed strategy rules; highlight 2026-03 capture vs full-period performance."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.portfolio_strategy import PortfolioConfig, backtest_portfolio, baseline_config
from panic_strategy.strategy_engine import load_ohlcv_data

OUTPUT = ROOT / "report" / "experiments" / "nasdaq_relaxed_entry_rules_comparison.html"


def rule_variants() -> list[tuple[str, str, PortfolioConfig]]:
    base = baseline_config()
    return [
        (
            "baseline",
            "当前规则（基准）",
            base,
        ),
        (
            "threshold",
            "① 阈值放宽：VIX≥27，日跌≤-1.5%",
            replace(base, vix_buy=27.0, nasdaq_drop_pct=-1.5),
        ),
        (
            "window2d",
            "② 2日窗口：2天内分别出现 VIX≥28 与日跌≤-2%",
            replace(base, use_2day_window=True),
        ),
        (
            "vix_dd",
            "③ 去掉日跌：VIX≥28 + 20日回撤≥6%",
            replace(base, require_daily_drop=False),
        ),
        (
            "vix27_dd",
            "④ ③+降VIX：VIX≥27 + 20日回撤≥6%（无日跌）",
            replace(base, require_daily_drop=False, vix_buy=27.0),
        ),
        (
            "index_dca",
            "⑤ 指数补仓：看 NASDAQ 60日高点回撤（非 sleeve）",
            replace(base, dca_on_index=True),
        ),
        (
            "no_ma200",
            "⑥ 均线下方允许战术抄底",
            replace(base, allow_below_ma200=True),
        ),
        (
            "combo_mild",
            "⑦ ①+②：阈值放宽 + 2日窗口",
            replace(base, vix_buy=27.0, nasdaq_drop_pct=-1.5, use_2day_window=True),
        ),
        (
            "combo_vix_dd",
            "⑧ ④+⑥：VIX27+回撤 + 均线下可买",
            replace(base, require_daily_drop=False, vix_buy=27.0, allow_below_ma200=True),
        ),
        (
            "combo_full",
            "⑨ 综合：④+⑤+⑥（推荐候选）",
            replace(
                base,
                require_daily_drop=False,
                vix_buy=27.0,
                allow_below_ma200=True,
                dca_on_index=True,
            ),
        ),
        (
            "combo_full_w2d",
            "⑩ ⑨+②：综合 + 2日窗口",
            replace(
                base,
                require_daily_drop=False,
                vix_buy=27.0,
                allow_below_ma200=True,
                dca_on_index=True,
                use_2day_window=True,
            ),
        ),
    ]


def score_result(s: dict) -> float:
    capture_bonus = 15.0 if s["captured_2026_03"] else 0.0
    return (
        s["sleeve_cagr_pct"] * 0.35
        + s["sleeve_return_pct"] * 0.08
        + s["sleeve_max_drawdown_pct"] * 0.12
        + min(s["win_rate_pct"], 100) * 0.08
        + capture_bonus
        - max(0, s["trades_per_year"] - 6) * 2.0
    )


def _fmt_capture(s: dict) -> str:
    if not s["captured_2026_03"]:
        return "❌ 未捕捉"
    ret = s.get("mar_2026_tactical_return_pct")
    if ret is not None:
        return f"✅ 捕捉 (+{ret:.1f}%)"
    return "✅ 捕捉(补仓/战术)"


def run_comparison() -> pd.DataFrame:
    df = load_ohlcv_data()
    rows = []
    for key, label, cfg in rule_variants():
        r = backtest_portfolio(df, cfg)
        s = r.stats
        s["score"] = score_result(s)
        s["key"] = key
        s["label"] = label
        rows.append(s)
    out = pd.DataFrame(rows)
    out.sort_values("score", ascending=False, inplace=True)
    return out


def build_html(df: pd.DataFrame, best_key: str) -> str:
    rows_html = ""
    for _, r in df.iterrows():
        highlight = " style='background:#ecfdf5'" if r["key"] == best_key else ""
        rows_html += (
            f"<tr{highlight}>"
            f"<td>{r['label']}</td>"
            f"<td>{_fmt_capture(r)}</td>"
            f"<td>{r['sleeve_cagr_pct']:.1f}%</td>"
            f"<td>{r['sleeve_return_pct']:.0f}%</td>"
            f"<td>{r['sleeve_max_drawdown_pct']:.1f}%</td>"
            f"<td>{r['win_rate_pct']:.0f}%</td>"
            f"<td>{r['trades_per_year']:.1f}</td>"
            f"<td>{int(r['tactical_rounds'])}</td>"
            f"<td>{int(r['dca_count'])}</td>"
            f"<td>{r['score']:.1f}</td>"
            f"</tr>"
        )

    best = df.iloc[0]
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>放宽规则对比</title>
<style>
body{{font-family:system-ui,sans-serif;padding:24px;background:#f4f6f9}}
.card{{background:#fff;padding:20px;border-radius:12px;margin-bottom:16px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
table{{width:100%;border-collapse:collapse;font-size:.88rem}}
th,td{{padding:8px 10px;border-bottom:1px solid #eee;text-align:left}}
th{{background:#f8fafc}}
.best{{border-left:4px solid #00CC96;padding-left:12px;background:#f0fdf4}}
</style></head><body>
<h1>策略放宽规则对比（2016–2026）</h1>
<div class="card best">
<h2>推荐：{best['label']}</h2>
<p>2026-03：{_fmt_capture(best)} · sleeve 年化 {best['sleeve_cagr_pct']:.1f}% · 
回撤 {best['sleeve_max_drawdown_pct']:.1f}% · {best['trades_per_year']:.1f} 次/年</p>
</div>
<div class="card">
<table>
<thead><tr>
<th>规则方案</th><th>2026-03</th><th>sleeve年化</th><th>sleeve总收益</th>
<th>sleeve回撤</th><th>战术胜率</th><th>次/年</th><th>战术轮</th><th>补仓</th><th>得分</th>
</tr></thead>
<tbody>{rows_html}</tbody>
</table>
<p style="color:#666;font-size:.85rem">得分综合考虑 sleeve 收益、回撤、2026-03 是否捕捉、交易频率。绿色行为推荐方案。</p>
</div>
<div class="card">
<h3>各放宽项说明</h3>
<ul>
<li><b>① 阈值放宽</b>：VIX 28→27，日跌 -2%→-1.5%，解决 3/27 差 0.07% 的问题</li>
<li><b>② 2日窗口</b>：2 天内分别出现高 VIX 和大跌即可，解决 3/26+3/27 拆分问题</li>
<li><b>③④ 去掉日跌</b>：VIX+20日回撤即买，不要求当天暴跌</li>
<li><b>⑤ 指数补仓</b>：按 NASDAQ 60日高点回撤补仓，sleeve 空仓时也能打弹药</li>
<li><b>⑥ 均线下可战术买</b>：跌破 MA200 仍允许 panic 战术仓（核心仓仍遵守 MA200）</li>
</ul>
</div>
</body></html>"""


def main() -> None:
    df = run_comparison()
    best_key = df.iloc[0]["key"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(df, best_key), encoding="utf-8")

    print("=" * 72)
    print("放宽规则对比（按综合得分排序）")
    print("=" * 72)
    for _, r in df.iterrows():
        mark = " ★" if r["key"] == best_key else ""
        print(
            f"{r['label']}{mark}\n"
            f"  2026-03: {_fmt_capture(r)} | sleeve年化{r['sleeve_cagr_pct']:.1f}% | "
            f"回撤{r['sleeve_max_drawdown_pct']:.1f}% | {r['trades_per_year']:.1f}次/年 | "
            f"战术{r['tactical_rounds']} 补仓{r['dca_count']} | 得分{r['score']:.1f}"
        )
    print(f"\nHTML 报告: {OUTPUT}")

    # Detail for best on 2026-03
    variants = {k: c for k, _, c in rule_variants()}
    best_cfg = variants[best_key]
    data = load_ohlcv_data()
    res = backtest_portfolio(data, best_cfg)
    print(f"\n推荐方案 2026-03~04 相关交易:")
    for t in res.trades:
        if t.entry_date >= pd.Timestamp("2026-03-01") and t.entry_date <= pd.Timestamp("2026-04-15"):
            print(f"  {t.entry_date.date()} {t.exit_reason} hold={t.hold_days} ret={t.return_pct:.2f}%")
    for e in res.dca_events:
        if e["date"] >= "2026-03-01" and e["date"] <= "2026-04-15":
            print(f"  DCA {e}")


if __name__ == "__main__":
    main()
