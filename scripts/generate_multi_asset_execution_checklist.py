#!/usr/bin/env python3
"""Printable trading execution checklist per asset."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from panic_strategy.multi_asset_engine import BH_WEIGHT
from panic_strategy.strategy_modes import (
    ASSET_SPECS,
    GRID_PROFILES,
    MODE_CYCLE_BOTTOM,
    MODE_GRID,
    MODE_NAMES,
    MODE_PANIC,
    MODE_VALUATION,
    _cycle_bottom_profile,
    _valuation_profile,
    run_all_modes,
)

OUTPUT = ROOT / "report" / "multi_asset_execution_checklist.html"


def _panic_rules(has_vix: bool) -> list[str]:
    if has_vix:
        return [
            f"底仓 {BH_WEIGHT*100:.0f}% 买入持有，不动",
            f"战术层 {(1-BH_WEIGHT)*100:.0f}% 资金，分 core(MA200) + 战术 + 储备",
            "战术买入：2 日内 VIX≥27 且日跌≤-1.5%；20 日回撤≥5%",
            "战术卖出：持有≥10 天且 VIX≤22，或满 120 天；冷却 45 天",
            "储备 DCA：sleeve 回撤 -8%/-13%/-20% 分档动用",
        ]
    return [
        f"底仓 {BH_WEIGHT*100:.0f}% 买入持有",
        f"战术层 {(1-BH_WEIGHT)*100:.0f}%：2 日内 日跌≤-3% 且波动率>历史中位数×1.15",
        "20 日回撤≥7%；卖出：波动回落或满 45 天",
        "储备 DCA：sleeve 回撤 -12%/-18%/-25%",
    ]


def _valuation_rules(spec) -> list[str]:
    p = _valuation_profile(spec.category, spec.key)
    tier_txt = " · ".join(f"回撤≤{t[0]}% 买{t[1]*100:.0f}%" for t in p["tiers"])
    lines = [
        f"初始底仓 {p['base_pct']*100:.0f}%，其余现金等待",
        f"监控 {p['lookback']} 日高点回撤，分档加仓：{tier_txt}",
        f"价格 > MA{p['ma_period']}×{p['trim_ma_mult']:.2f} 且现金<{p['trim_if_cash_below']*100:.0f}% 时减仓 15%",
        "组合创新高后，已触发 DCA 档位重置",
    ]
    if spec.key == "shenhua":
        lines.append("辅助：高股息持有为主，煤价暴跌时分档加，不强求战术交易")
    return lines


def _cycle_bottom_rules(spec) -> list[str]:
    p = _cycle_bottom_profile(spec.key)
    tier_txt = " · ".join(f"回撤≤{t[0]}% 买{t[1]*100:.0f}%" for t in p["entry_tiers"])
    return [
        "平时 100% 空仓，不持仓、不网格、不 panic",
        f"监控 {p['lookback']} 日高点回撤，仅周期底部分档买入：{tier_txt}",
        f"最大仓位 {p['max_position_pct']*100:.0f}%，分档各触发一次",
        f"卖出：价>MA{p['exit_ma']} 且盈利≥{p['exit_gain_pct']:.0f}%，"
        f"或自谷底反弹≥{p['exit_recovery_from_trough_pct']:.0f}%，或持有>{p['max_hold_days']}天",
        f"清仓后冷却 {p['cooldown_days']} 天；结合猪价/禽价确认后再手动下单",
    ]


def _grid_rules(spec) -> list[str]:
    g = GRID_PROFILES[spec.category]
    return [
        f"初始投入 {(1-g['cash_reserve'])*100:.0f}%，保留 {g['cash_reserve']*100:.0f}% 现金",
        f"网格间距 {g['spacing_pct']:.1f}%，每格买卖 {g['trade_size']*100:.0f}% 资金",
        f"最多 {g['bands']} 格上下，单日最多推进 2 格",
        "价格下穿网格 → 买入；上穿 → 卖出",
    ]


def _rules_for(spec) -> list[str]:
    mode = spec.assigned_mode()
    if mode == MODE_PANIC:
        return _panic_rules(spec.has_vix)
    if mode == MODE_VALUATION:
        return _valuation_rules(spec)
    if mode == MODE_CYCLE_BOTTOM:
        return _cycle_bottom_rules(spec)
    return _grid_rules(spec)


def _card(spec, results) -> str:
    mode = spec.assigned_mode()
    s = results[mode].stats
    bh = results["buy_hold"].stats
    rules = _rules_for(spec)
    rule_html = "".join(f"<li>{r}</li>" for r in rules)
    return f"""
<div class="asset-card">
  <div class="header">
    <h3>{spec.name}</h3>
    <span class="badge badge-{mode}">{MODE_NAMES[mode]}</span>
  </div>
  <p class="note">{spec.strategy_note}</p>
  <div class="stats">
    <span>年化 <b>{s['cagr_pct']:.1f}%</b></span>
    <span>回撤 <b>{s['max_drawdown_pct']:.1f}%</b></span>
    <span>Calmar <b>{s['calmar']:.2f}</b></span>
    <span>BH {bh['cagr_pct']:.1f}%</span>
  </div>
  <ol class="rules">{rule_html}</ol>
  <p class="check">□ 已设置价格/回撤提醒 &nbsp; □ 仓位 ≤ 建议上限 &nbsp; □ 符合买入条件</p>
</div>"""


def build_html(all_results: dict) -> str:
    panic_specs = [s for s in ASSET_SPECS if s.assigned_mode() == MODE_PANIC]
    val_specs = [s for s in ASSET_SPECS if s.assigned_mode() == MODE_VALUATION]
    grid_specs = [s for s in ASSET_SPECS if s.assigned_mode() == MODE_GRID]
    cycle_specs = [s for s in ASSET_SPECS if s.assigned_mode() == MODE_CYCLE_BOTTOM]

    sections = []
    for title, specs in [
        ("Panic 混合", panic_specs),
        ("估值 / 周期 DCA", val_specs),
        ("周期底手动（平时空仓）", cycle_specs),
        ("网格交易", grid_specs),
    ]:
        cards = "".join(_card(s, all_results[s.key]) for s in specs if s.key in all_results)
        sections.append(f"<h2>{title}（{len(specs)} 只）</h2><div class='grid'>{cards}</div>")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>交易执行清单</title>
<style>
@media print {{
  body {{ padding: 0; background: #fff; }}
  .asset-card {{ break-inside: avoid; box-shadow: none; border: 1px solid #ddd; }}
  .no-print {{ display: none; }}
}}
body {{ font-family: system-ui, sans-serif; background: #f4f6f9; padding: 24px; line-height: 1.6; }}
h1 {{ margin: 0 0 4px; }}
.sub {{ color: #666; margin-bottom: 20px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }}
.asset-card {{ background: #fff; border-radius: 10px; padding: 16px 18px; box-shadow: 0 2px 6px rgba(0,0,0,.06); }}
.header {{ display: flex; justify-content: space-between; align-items: center; }}
h3 {{ margin: 0; font-size: 1.05rem; }}
.badge {{ font-size: .72rem; padding: 3px 8px; border-radius: 4px; font-weight: 600; }}
.badge-panic {{ background: #eef2ff; color: #4338ca; }}
.badge-valuation {{ background: #ecfdf5; color: #047857; }}
.badge-grid {{ background: #fff7ed; color: #c2410c; }}
.badge-cycle_bottom {{ background: #ecfeff; color: #0e7490; }}
.note {{ color: #64748b; font-size: .85rem; margin: 8px 0; }}
.stats {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: .82rem; background: #f8fafc; padding: 8px; border-radius: 6px; }}
.rules {{ margin: 10px 0; padding-left: 20px; font-size: .88rem; }}
.rules li {{ margin: 4px 0; }}
.check {{ font-size: .8rem; color: #475569; border-top: 1px dashed #e2e8f0; padding-top: 8px; margin: 0; }}
.btn {{ background: #2563eb; color: #fff; border: none; padding: 10px 20px; border-radius: 8px; cursor: pointer; }}
</style>
</head>
<body>
<h1>交易执行清单</h1>
<p class="sub">共 {len(all_results)} 个标的 · 单标的建议仓位 ≤ 总资金 5–10%（ETF 可更高）· 生成后请打印或存 PDF</p>
<p class="no-print"><button class="btn" onclick="window.print()">打印 / 存 PDF</button></p>

{"".join(sections)}

<div class="asset-card" style="margin-top:24px">
<h3>总组合纪律</h3>
<ol>
<li>每只标的只执行<strong>指定策略</strong>，不混用规则</li>
<li>战术/Panic 层：同时满足条件才买，卖出后尊重冷却期</li>
<li>估值 DCA：分档只触发一次，创新高重置</li>
<li>周期底手动：平时空仓，仅深度回撤分档买；卖出后长冷却</li>
<li>网格：保留足够现金，不追单格以上重仓</li>
<li>单标的最大仓位：个股 5%，ETF 15%，美股指数 45%</li>
</ol>
</div>
</body>
</html>"""


def main() -> None:
    all_results = {}
    for spec in ASSET_SPECS:
        path = ROOT / "historical_data" / spec.file
        if path.exists():
            all_results[spec.key] = run_all_modes(spec)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(all_results), encoding="utf-8")
    print(f"清单: {OUTPUT}")

    for key in ("wens", "shenhua"):
        if key not in all_results:
            continue
        spec = next(s for s in ASSET_SPECS if s.key == key)
        mode = spec.assigned_mode()
        s = all_results[key][mode].stats
        bh = all_results[key]["buy_hold"].stats
        print(f"  {spec.name} {MODE_NAMES[mode][:8]}: 年化{s['cagr_pct']:.1f}% 回撤{s['max_drawdown_pct']:.1f}% (BH {bh['cagr_pct']:.1f}%)")


if __name__ == "__main__":
    main()
