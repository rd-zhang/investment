"""Strategy modes: panic hybrid, valuation DCA, grid, cycle-bottom (manual)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .multi_asset_engine import (
    BH_WEIGHT,
    DATA_DIR,
    INITIAL_CAPITAL,
    _read_ohlcv,
    ashare_tactical_config,
    backtest_ashare,
    backtest_portfolio,
    load_vix,
    us_tactical_config,
)
from .portfolio_strategy import PortfolioConfig

MODE_PANIC = "panic"
MODE_VALUATION = "valuation"
MODE_GRID = "grid"
MODE_CYCLE_BOTTOM = "cycle_bottom"
MODE_BUY_HOLD = "buy_hold"

MODE_NAMES = {
    MODE_PANIC: "Panic 混合 (75%底仓+25%战术)",
    MODE_VALUATION: "估值/周期 DCA",
    MODE_GRID: "网格交易",
    MODE_CYCLE_BOTTOM: "周期底手动 (平时空仓)",
    MODE_BUY_HOLD: "买入持有",
}


@dataclass
class AssetSpec:
    key: str
    file: str
    name: str
    category: str
    recommended_mode: str = ""
    strategy_note: str = ""
    has_vix: bool = False

    def assigned_mode(self) -> str:
        if self.recommended_mode:
            return self.recommended_mode
        return RECOMMENDED_MODE.get(self.category, MODE_PANIC)


ASSET_SPECS: list[AssetSpec] = [
    # --- 指数 / ETF ---
    AssetSpec("nasdaq", "nasdaq100_10y.csv", "NASDAQ100", "us_index", MODE_PANIC, "VIX 恐慌双信号", True),
    AssetSpec("sp500", "sp500_10y.csv", "标普500", "us_index", MODE_PANIC, "VIX 恐慌双信号", True),
    AssetSpec("csi300", "csi300_10y.csv", "沪深300", "ashare_etf", MODE_PANIC, "宽基高 Beta"),
    AssetSpec("star50", "start50_10y.csv", "科创50", "ashare_etf", MODE_PANIC, "硬科技高波动"),
    AssetSpec("chinext", "159915_10y.csv", "创业板ETF(159915)", "ashare_etf", MODE_PANIC, "成长宽基"),
    # --- 收息 / 周期 ---
    AssetSpec("yangtze", "600900.csv", "长江电力", "utility", MODE_VALUATION, "低波动收息，分档抄底"),
    AssetSpec("muyuan", "002714_10y.csv", "牧原股份", "cycle", MODE_VALUATION, "猪周期，深跌分批"),
    AssetSpec("wens", "300498_10y.csv", "温氏股份", "cycle", MODE_CYCLE_BOTTOM, "猪周期底手动买，平时空仓"),
    AssetSpec("cnooc", "600938_10y.csv", "中国海油", "energy", MODE_VALUATION, "油价周期上游"),
    AssetSpec("shenhua", "601088_10y.csv", "中国神华", "energy", MODE_VALUATION, "煤价+高分红"),
    AssetSpec("zijin", "601899_10y.csv", "紫金矿业", "commodity", MODE_VALUATION, "铜金大宗周期"),
    # --- 高 Beta / 成长 ---
    AssetSpec("catl", "300750_10y.csv", "宁德时代", "growth_tech", MODE_PANIC, "新能源龙头，大跌反弹"),
    AssetSpec("byd", "002594_10y.csv", "比亚迪", "growth_tech", MODE_PANIC, "整车+电池高 Beta"),
    AssetSpec("eastmoney", "300059_10y.csv", "东方财富", "broker", MODE_PANIC, "券商牛市放大器"),
    # --- 新消费 / 网格 ---
    AssetSpec("dongpeng", "605499_10y.csv", "东鹏饮料", "growth_consumer", MODE_GRID, "饮料成长，区间震荡"),
    AssetSpec("proya", "603605_10y.csv", "珀莱雅", "growth_consumer", MODE_GRID, "美妆成长，网格吃波动"),
]

VALUATION_PROFILES: dict[str, dict] = {
    "utility": {
        "base_pct": 0.75,
        "ma_period": 250,
        "lookback": 120,
        "tiers": [(-8, 0.12), (-12, 0.18), (-18, 0.22)],
    },
    "energy": {
        "base_pct": 0.55,
        "ma_period": 200,
        "lookback": 120,
        "tiers": [(-12, 0.15), (-20, 0.20), (-30, 0.25)],
    },
    "cycle": {
        "base_pct": 0.35,
        "ma_period": 250,
        "lookback": 180,
        "tiers": [(-20, 0.10), (-30, 0.15), (-40, 0.20), (-50, 0.25)],
    },
    "ashare_etf": {
        "base_pct": 0.55,
        "ma_period": 200,
        "lookback": 120,
        "tiers": [(-10, 0.15), (-18, 0.20), (-28, 0.25)],
    },
    "growth_consumer": {
        "base_pct": 0.45,
        "ma_period": 200,
        "lookback": 120,
        "tiers": [(-15, 0.12), (-25, 0.18), (-35, 0.22)],
    },
    "us_index": {
        "base_pct": 0.60,
        "ma_period": 200,
        "lookback": 120,
        "tiers": [(-8, 0.15), (-15, 0.20), (-22, 0.25)],
    },
    "growth_tech": {
        "base_pct": 0.50,
        "ma_period": 200,
        "lookback": 120,
        "tiers": [(-12, 0.15), (-22, 0.20), (-32, 0.25)],
    },
    "broker": {
        "base_pct": 0.45,
        "ma_period": 200,
        "lookback": 90,
        "tiers": [(-15, 0.15), (-25, 0.20), (-35, 0.25)],
    },
    "commodity": {
        "base_pct": 0.40,
        "ma_period": 200,
        "lookback": 150,
        "tiers": [(-18, 0.12), (-28, 0.18), (-40, 0.22)],
    },
}

# 个股级估值 DCA 参数微调
ASSET_VALUATION_OVERRIDES: dict[str, dict] = {
    "shenhua": {
        "base_pct": 0.70,
        "ma_period": 250,
        "lookback": 150,
        "tiers": [(-10, 0.10), (-16, 0.14), (-24, 0.18)],
        "trim_ma_mult": 1.15,
        "trim_if_cash_below": 0.20,
    },
    "muyuan": {
        "base_pct": 0.30,
        "lookback": 200,
        "tiers": [(-22, 0.10), (-32, 0.14), (-42, 0.18), (-52, 0.22)],
    },
}

# 周期底手动买：默认空仓，仅深度回撤分批建仓，反弹后清仓
CYCLE_BOTTOM_DEFAULT: dict = {
    "lookback": 360,
    "entry_tiers": [(-38, 0.25), (-48, 0.25), (-58, 0.20)],
    "max_position_pct": 0.70,
    "exit_ma": 120,
    "exit_gain_pct": 30.0,
    "exit_recovery_from_trough_pct": 45.0,
    "max_hold_days": 540,
    "cooldown_days": 120,
}

ASSET_CYCLE_BOTTOM_PROFILES: dict[str, dict] = {
    "wens": {
        "lookback": 360,
        "entry_tiers": [(-40, 0.25), (-50, 0.25), (-58, 0.15)],
        "max_position_pct": 0.65,
        "exit_ma": 120,
        "exit_gain_pct": 35.0,
        "exit_recovery_from_trough_pct": 50.0,
        "max_hold_days": 600,
        "cooldown_days": 150,
    },
}

GRID_PROFILES: dict[str, dict] = {
    "utility": {"spacing_pct": 3.0, "trade_size": 0.08, "bands": 8, "cash_reserve": 0.35},
    "energy": {"spacing_pct": 5.0, "trade_size": 0.10, "bands": 10, "cash_reserve": 0.30},
    "cycle": {"spacing_pct": 8.0, "trade_size": 0.10, "bands": 12, "cash_reserve": 0.40},
    "ashare_etf": {"spacing_pct": 5.0, "trade_size": 0.10, "bands": 10, "cash_reserve": 0.30},
    "growth_consumer": {"spacing_pct": 6.0, "trade_size": 0.08, "bands": 10, "cash_reserve": 0.35},
    "us_index": {"spacing_pct": 4.0, "trade_size": 0.10, "bands": 10, "cash_reserve": 0.30},
    "growth_tech": {"spacing_pct": 6.0, "trade_size": 0.10, "bands": 12, "cash_reserve": 0.30},
    "broker": {"spacing_pct": 7.0, "trade_size": 0.10, "bands": 12, "cash_reserve": 0.35},
    "commodity": {"spacing_pct": 6.0, "trade_size": 0.10, "bands": 12, "cash_reserve": 0.35},
}

RECOMMENDED_MODE: dict[str, str] = {
    "us_index": MODE_PANIC,
    "ashare_etf": MODE_PANIC,
    "utility": MODE_VALUATION,
    "energy": MODE_VALUATION,
    "cycle": MODE_VALUATION,
    "commodity": MODE_VALUATION,
    "growth_tech": MODE_PANIC,
    "broker": MODE_PANIC,
    "growth_consumer": MODE_GRID,
}


@dataclass
class ModeResult:
    asset_key: str
    asset_name: str
    mode: str
    equity: pd.Series
    stats: dict
    events: list[dict] = field(default_factory=list)


_DATA: dict[str, pd.DataFrame] = {}


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["close"] > 0].copy()
    out = out[out["pct"].abs() <= 22].reset_index(drop=True)
    for i in range(len(out)):
        window = out.iloc[i : i + 20]
        if len(window) < 20:
            break
        if (window["close"] > 3).all() and (window["pct"].abs() <= 15).all():
            return out.iloc[i:].reset_index(drop=True)
    return out[out["close"] > 3].reset_index(drop=True)


def load_spec(spec: AssetSpec) -> pd.DataFrame:
    if spec.key not in _DATA:
        df = _clean_df(_read_ohlcv(DATA_DIR / spec.file))
        if spec.has_vix:
            df = pd.merge(df, load_vix(), on="date", how="left")
        else:
            df["vix_close"] = np.nan
            df["realized_vol"] = df["pct"].rolling(20, min_periods=10).std() * np.sqrt(252)
            vol_med = df["realized_vol"].rolling(252, min_periods=60).median()
            df["vol_elevated"] = df["realized_vol"] > vol_med * 1.15
        _DATA[spec.key] = df
    return _DATA[spec.key]


def _stats(equity: pd.Series, capital: float = INITIAL_CAPITAL) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {"cagr_pct": 0, "max_drawdown_pct": 0, "total_return_pct": 0, "calmar": 0}
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = eq / eq.cummax() - 1.0
    cagr = (eq.iloc[-1] / capital) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": mdd * 100.0,
        "total_return_pct": (eq.iloc[-1] / capital - 1.0) * 100.0,
        "calmar": calmar,
        "years": years,
    }


def backtest_buy_hold(df: pd.DataFrame, capital: float = INITIAL_CAPITAL) -> ModeResult:
    idx = df.set_index("date")["close"]
    equity = capital * (idx / idx.iloc[0])
    return ModeResult("", "", MODE_BUY_HOLD, equity, _stats(equity, capital))


def backtest_panic_hybrid(
    df: pd.DataFrame,
    has_vix: bool,
    capital: float = INITIAL_CAPITAL,
    bh_weight: float = BH_WEIGHT,
) -> ModeResult:
    df_idx = df.set_index("date")
    bh_cap = capital * bh_weight
    tac_cap = capital * (1.0 - bh_weight)
    bh_eq = bh_cap * (df_idx["close"] / df_idx["close"].iloc[0])

    if has_vix:
        cfg = replace(us_tactical_config(), total_capital=tac_cap, nasdaq_weight=1.0)
        tac = backtest_portfolio(df, cfg)
    else:
        cfg = replace(ashare_tactical_config(), total_capital=tac_cap, nasdaq_weight=1.0)
        tac = backtest_ashare(df, cfg)

    equity = bh_eq.add(tac.equity_total, fill_value=0)
    stats = _stats(equity, capital)
    tr = [
        t.return_pct
        for t in tac.trades
        if t.hold_days > 0 and t.exit_reason.startswith("tactical_")
    ]
    stats["tactical_rounds"] = tac.stats["tactical_rounds"]
    stats["win_rate_pct"] = (sum(1 for r in tr if r > 0) / len(tr) * 100.0) if tr else 0.0
    stats["trades_per_year"] = tac.stats["trades_per_year"]

    events = [
        {"date": t.entry_date, "type": "buy", "price": t.entry_price, "label": "panic买"}
        for t in tac.trades
        if t.exit_reason == "tactical_enter"
    ] + [
        {"date": t.exit_date, "type": "sell", "price": t.exit_price, "label": "panic卖"}
        for t in tac.trades
        if t.hold_days > 0 and t.exit_reason.startswith("tactical_")
    ]
    return ModeResult("", "", MODE_PANIC, equity, stats, events)


def _valuation_profile(category: str, asset_key: str = "") -> dict:
    prof = VALUATION_PROFILES[category].copy()
    if asset_key in ASSET_VALUATION_OVERRIDES:
        prof.update(ASSET_VALUATION_OVERRIDES[asset_key])
    prof.setdefault("trim_ma_mult", 1.12)
    prof.setdefault("trim_if_cash_below", 0.25)
    return prof


def backtest_valuation_dca(
    df: pd.DataFrame,
    category: str,
    capital: float = INITIAL_CAPITAL,
    asset_key: str = "",
) -> ModeResult:
    prof = _valuation_profile(category, asset_key)
    ma_p = prof["ma_period"]
    lb = prof["lookback"]
    base_pct = prof["base_pct"]

    cash = capital * (1.0 - base_pct)
    shares = (capital * base_pct) / df.iloc[0]["close"]
    tiers_fired: set[int] = set()
    peak = capital
    events: list[dict] = []

    equity_vals: list[float] = []
    dates: list[pd.Timestamp] = []

    for i, row in df.iterrows():
        if i < max(ma_p, lb):
            price = row["close"]
            eq = cash + shares * price
            equity_vals.append(eq)
            dates.append(row["date"])
            continue

        window = df.iloc[max(0, i - lb + 1) : i + 1]
        high_lb = window["close"].max()
        dd_pct = (row["close"] / high_lb - 1.0) * 100.0
        ma = df.iloc[max(0, i - ma_p + 1) : i + 1]["close"].mean()

        price = row["close"]
        eq = cash + shares * price
        if eq > peak:
            peak = eq
            tiers_fired.clear()

        for ti, (threshold, deploy_pct) in enumerate(prof["tiers"]):
            if ti in tiers_fired:
                continue
            if dd_pct > threshold:
                continue
            deploy = min(capital * deploy_pct, cash)
            if deploy > 100:
                shares += deploy / price
                cash -= deploy
                tiers_fired.add(ti)
                events.append(
                    {
                        "date": row["date"],
                        "type": "buy",
                        "price": price,
                        "label": f"DCA{ti+1}",
                    }
                )

        if shares > 0 and price > ma * prof["trim_ma_mult"] and cash < capital * prof["trim_if_cash_below"]:
            trim = min(shares * 0.15, (shares * price) * 0.15 / price)
            if trim * price > 100:
                shares -= trim
                cash += trim * price
                events.append(
                    {"date": row["date"], "type": "sell", "price": price, "label": "高估减仓"}
                )

        eq = cash + shares * price
        equity_vals.append(eq)
        dates.append(row["date"])

    equity = pd.Series(equity_vals, index=pd.DatetimeIndex(dates))
    stats = _stats(equity, capital)
    stats["dca_count"] = sum(1 for e in events if e["type"] == "buy")
    return ModeResult("", "", MODE_VALUATION, equity, stats, events)


def backtest_grid(
    df: pd.DataFrame,
    category: str,
    capital: float = INITIAL_CAPITAL,
) -> ModeResult:
    prof = GRID_PROFILES[category]
    spacing = prof["spacing_pct"] / 100.0
    trade_size = prof["trade_size"]
    bands = prof["bands"]
    cash_reserve = prof["cash_reserve"]

    init_price = df.iloc[0]["close"]
    center = init_price
    cash = capital * cash_reserve
    investable = capital * (1.0 - cash_reserve)
    shares = investable / init_price
    last_level = 0
    events: list[dict] = []

    equity_vals: list[float] = []
    dates: list[pd.Timestamp] = []

    for _, row in df.iterrows():
        price = row["close"]
        rel = (price / center - 1.0) / spacing
        level = int(np.floor(rel + 0.5))
        level = max(-bands, min(bands, level))

        if level < last_level and cash > capital * trade_size * 0.5:
            steps = min(last_level - level, 2)
            for _ in range(steps):
                if cash <= capital * trade_size * 0.5:
                    break
                amt = capital * trade_size
                buy = min(amt, cash)
                shares += buy / price
                cash -= buy
                events.append(
                    {"date": row["date"], "type": "buy", "price": price, "label": "网格买"}
                )
            last_level = level

        elif level > last_level and shares * price > capital * trade_size * 0.5:
            steps = min(level - last_level, 2)
            for _ in range(steps):
                sell_val = capital * trade_size
                sell_sh = min(sell_val / price, shares * 0.5)
                if sell_sh * price <= 100:
                    break
                shares -= sell_sh
                cash += sell_sh * price
                events.append(
                    {"date": row["date"], "type": "sell", "price": price, "label": "网格卖"}
                )
            last_level = level

        eq = cash + shares * price
        equity_vals.append(eq)
        dates.append(row["date"])

    equity = pd.Series(equity_vals, index=pd.DatetimeIndex(dates))
    stats = _stats(equity, capital)
    stats["grid_trades"] = len(events)
    return ModeResult("", "", MODE_GRID, equity, stats, events)


def _cycle_bottom_profile(asset_key: str = "") -> dict:
    prof = CYCLE_BOTTOM_DEFAULT.copy()
    if asset_key in ASSET_CYCLE_BOTTOM_PROFILES:
        prof.update(ASSET_CYCLE_BOTTOM_PROFILES[asset_key])
    return prof


def backtest_cycle_bottom(
    df: pd.DataFrame,
    capital: float = INITIAL_CAPITAL,
    asset_key: str = "",
) -> ModeResult:
    """Idle in cash; enter only on deep cycle drawdown tiers; exit on recovery."""
    prof = _cycle_bottom_profile(asset_key)
    lb = prof["lookback"]
    cash = float(capital)
    shares = 0.0
    tiers_fired: set[int] = set()
    in_cycle = False
    cycle_trough = float("inf")
    entry_idx: int | None = None
    last_exit_idx = -prof["cooldown_days"] - 1
    events: list[dict] = []
    equity_vals: list[float] = []
    dates: list[pd.Timestamp] = []

    for i, row in df.iterrows():
        price = row["close"]
        date = row["date"]

        if i >= lb:
            window = df.iloc[i - lb + 1 : i + 1]
            high_lb = window["close"].max()
            dd_pct = (price / high_lb - 1.0) * 100.0
            ma_exit = df.iloc[max(0, i - prof["exit_ma"] + 1) : i + 1]["close"].mean()
        else:
            dd_pct = 0.0
            ma_exit = np.nan

        if shares > 0:
            cycle_trough = min(cycle_trough, price)
            hold_days = i - entry_idx if entry_idx is not None else 0
            avg_cost = (capital - cash) / shares if shares > 0 else price
            gain_pct = (price / avg_cost - 1.0) * 100.0
            recovery = (price / cycle_trough - 1.0) * 100.0 if cycle_trough > 0 else 0.0

            exit_reason = ""
            if not pd.isna(ma_exit) and price > ma_exit and gain_pct >= prof["exit_gain_pct"]:
                exit_reason = "ma_gain"
            elif recovery >= prof["exit_recovery_from_trough_pct"] and gain_pct > 5:
                exit_reason = "trough_recovery"
            elif hold_days >= prof["max_hold_days"]:
                exit_reason = "max_hold"

            if exit_reason:
                cash += shares * price
                events.append(
                    {
                        "date": date,
                        "type": "sell",
                        "price": price,
                        "label": f"周期卖({exit_reason})",
                    }
                )
                shares = 0.0
                in_cycle = False
                tiers_fired.clear()
                cycle_trough = float("inf")
                entry_idx = None
                last_exit_idx = i

        invested = capital - cash
        if (
            i >= lb
            and (i - last_exit_idx) > prof["cooldown_days"]
            and invested < capital * prof["max_position_pct"] - 100
        ):
            for ti, (threshold, deploy_pct) in enumerate(prof["entry_tiers"]):
                if ti in tiers_fired:
                    continue
                if dd_pct > threshold:
                    continue
                room = capital * prof["max_position_pct"] - invested
                deploy = min(capital * deploy_pct, cash, room)
                if deploy > 100:
                    shares += deploy / price
                    cash -= deploy
                    tiers_fired.add(ti)
                    if entry_idx is None:
                        entry_idx = i
                        in_cycle = True
                        cycle_trough = price
                    events.append(
                        {
                            "date": date,
                            "type": "buy",
                            "price": price,
                            "label": f"周期底{ti+1}",
                        }
                    )
                    invested = capital - cash

        eq = cash + shares * price
        equity_vals.append(eq)
        dates.append(date)

    equity = pd.Series(equity_vals, index=pd.DatetimeIndex(dates))
    stats = _stats(equity, capital)
    stats["cycle_entries"] = sum(1 for e in events if e["type"] == "buy")
    stats["cycle_exits"] = sum(1 for e in events if e["type"] == "sell")
    return ModeResult("", "", MODE_CYCLE_BOTTOM, equity, stats, events)


def run_all_modes(spec: AssetSpec, start: str | None = None) -> dict[str, ModeResult]:
    df = load_spec(spec)
    if start:
        df = df[df["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    if len(df) < 60:
        return {}

    results: dict[str, ModeResult] = {}
    results[MODE_BUY_HOLD] = backtest_buy_hold(df)
    results[MODE_PANIC] = backtest_panic_hybrid(df, spec.has_vix)
    results[MODE_VALUATION] = backtest_valuation_dca(df, spec.category, asset_key=spec.key)
    results[MODE_GRID] = backtest_grid(df, spec.category)
    results[MODE_CYCLE_BOTTOM] = backtest_cycle_bottom(df, asset_key=spec.key)

    for r in results.values():
        r.asset_key = spec.key
        r.asset_name = spec.name
    return results


def best_mode(results: dict[str, ModeResult], spec: AssetSpec) -> str:
    """Pick best mode by Calmar among modes with CAGR >= 75% of buy-hold."""
    bh = results.get(MODE_BUY_HOLD)
    bh_cagr = bh.stats["cagr_pct"] if bh else 0.0
    floor = max(bh_cagr * 0.75, 2.0) if bh_cagr > 0 else 2.0
    candidates = [MODE_PANIC, MODE_VALUATION, MODE_GRID]
    if MODE_CYCLE_BOTTOM in results and spec.assigned_mode() == MODE_CYCLE_BOTTOM:
        candidates.append(MODE_CYCLE_BOTTOM)
    scored = []
    for m in candidates:
        if m not in results:
            continue
        s = results[m].stats
        if s["cagr_pct"] < floor or s["max_drawdown_pct"] <= -90:
            continue
        scored.append((m, s["calmar"], s["cagr_pct"]))
    if scored:
        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return scored[0][0]
    return spec.assigned_mode()


def run_assigned_strategy(spec: AssetSpec) -> ModeResult | None:
    """Return backtest for the assigned (recommended) strategy only."""
    results = run_all_modes(spec)
    mode = spec.assigned_mode()
    return results.get(mode)


if __name__ == "__main__":
    print(f"{'资产':12} {'模式':8} {'年化':>7} {'回撤':>7} {'Calmar':>7}")
    for spec in ASSET_SPECS:
        res = run_all_modes(spec)
        if not res:
            print(f"{spec.name}: 数据不足")
            continue
        best = best_mode(res, spec)
        modes = (MODE_BUY_HOLD, MODE_PANIC, MODE_VALUATION, MODE_GRID, MODE_CYCLE_BOTTOM)
        for mode in modes:
            if mode not in res:
                continue
            s = res[mode].stats
            tag = ""
            if mode == spec.assigned_mode():
                tag += "◆"
            if mode == best:
                tag += "*"
            print(
                f"{spec.name:12} {MODE_NAMES[mode][:10]:10} {s['cagr_pct']:6.1f}% "
                f"{s['max_drawdown_pct']:6.1f}% {s['calmar']:6.2f} {tag}"
            )
        print()
