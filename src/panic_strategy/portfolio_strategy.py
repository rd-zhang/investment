"""Multi-sleeve portfolio: NASDAQ allocation, core/tactical/reserve, drawdown DCA."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .backtest_panic_strategy import Trade
from .strategy_engine import load_ohlcv_data


@dataclass(frozen=True)
class DrawdownTier:
    drawdown_pct: float
    deploy_reserve_pct: float
    min_vix: float = 0.0


@dataclass(frozen=True)
class PortfolioConfig:
    """
    total_capital: 总资金
    nasdaq_weight: 分配给 NASDAQ 的比例，其余 idle 可投标普/沪深300/黄金等
    reserve_weight: sleeve 内永远保留的补仓弹药（不参与日常）
    tactical_weight: sleeve 内战术仓上限（双信号恐慌抄底）
    剩余 = 核心仓，由 200 日均线控制进出场
    """

    total_capital: float = 100_000.0
    nasdaq_weight: float = 0.40

    reserve_weight: float = 0.15
    tactical_weight: float = 0.25

    vix_buy: float = 28.0
    vix_sell: float = 22.0
    nasdaq_drop_pct: float = -2.0
    drawdown_20_min: float = -6.0
    ma200_buffer: float = 0.92
    tactical_min_hold: int = 10
    tactical_max_hold: int = 120
    tactical_cooldown: int = 45

    drawdown_tiers: tuple[DrawdownTier, ...] = (
        DrawdownTier(-8.0, 0.35, 20.0),
        DrawdownTier(-13.0, 0.35, 0.0),
        DrawdownTier(-20.0, 0.30, 0.0),
    )
    dca_cooldown_days: int = 12

    # --- 放宽规则开关 ---
    use_2day_window: bool = False
    require_daily_drop: bool = True
    allow_below_ma200: bool = False
    dca_on_index: bool = False
    index_dd_lookback: int = 60

    @property
    def core_weight(self) -> float:
        return 1.0 - self.reserve_weight - self.tactical_weight


@dataclass
class PortfolioResult:
    config: PortfolioConfig
    equity_total: pd.Series
    equity_sleeve: pd.Series
    nasdaq_exposure_pct: pd.Series
    trades: list[Trade]
    stats: dict
    dca_events: list[dict]


def prepare_df(df: pd.DataFrame, cfg: PortfolioConfig) -> pd.DataFrame:
    out = df.copy()
    out["ma200"] = out["close"].rolling(200, min_periods=200).mean()
    out["high_20"] = out["close"].rolling(20, min_periods=20).max()
    out["drawdown_20_pct"] = (out["close"] / out["high_20"] - 1.0) * 100.0
    if cfg.dca_on_index or cfg.index_dd_lookback:
        col = f"high_{cfg.index_dd_lookback}"
        out[col] = out["close"].rolling(cfg.index_dd_lookback, min_periods=cfg.index_dd_lookback).max()
        out["idx_dd_pct"] = (out["close"] / out[col] - 1.0) * 100.0
    return out


def _trend_ok(row: pd.Series, cfg: PortfolioConfig) -> bool:
    if cfg.allow_below_ma200:
        return True
    if pd.isna(row["ma200"]):
        return False
    return row["close"] >= row["ma200"] * cfg.ma200_buffer


def _tactical_entry(df: pd.DataFrame, i: int, row: pd.Series, cfg: PortfolioConfig) -> bool:
    if row["drawdown_20_pct"] > cfg.drawdown_20_min:
        return False
    if not _trend_ok(row, cfg):
        return False

    if not cfg.require_daily_drop:
        return row["vix_close"] >= cfg.vix_buy

    if cfg.use_2day_window:
        had_vix = False
        had_drop = False
        for j in range(max(0, i - 1), i + 1):
            r = df.iloc[j]
            if r["vix_close"] >= cfg.vix_buy:
                had_vix = True
            if r["pct"] <= cfg.nasdaq_drop_pct:
                had_drop = True
        return had_vix and had_drop

    return row["pct"] <= cfg.nasdaq_drop_pct and row["vix_close"] >= cfg.vix_buy


def _dual_exit(row: pd.Series, hold_days: int, cfg: PortfolioConfig) -> tuple[bool, str]:
    if hold_days >= cfg.tactical_min_hold and row["vix_close"] <= cfg.vix_sell:
        return True, "vix_below_sell"
    if hold_days >= cfg.tactical_max_hold:
        return True, "max_hold"
    return False, ""


def backtest_portfolio(df: pd.DataFrame, cfg: PortfolioConfig) -> PortfolioResult:
    df = prepare_df(df, cfg)
    sleeve_cap = cfg.total_capital * cfg.nasdaq_weight
    idle_cap = cfg.total_capital - sleeve_cap

    reserve_cap = sleeve_cap * cfg.reserve_weight
    tactical_cap = sleeve_cap * cfg.tactical_weight
    core_cap = sleeve_cap * cfg.core_weight

    sleeve_cash = sleeve_cap - reserve_cap
    reserve_cash = reserve_cap
    initial_reserve = reserve_cap

    core_shares = 0.0
    dca_shares = 0.0
    tactical_shares = 0.0

    in_core = False
    in_tactical = False
    tactical_entry_idx: int | None = None
    tactical_entry_price = 0.0
    last_tactical_exit_idx = -cfg.tactical_cooldown - 1
    last_dca_idx = -cfg.dca_cooldown_days - 1
    tiers_fired: set[int] = set()
    sleeve_peak = sleeve_cap

    trades: list[Trade] = []
    dca_events: list[dict] = []
    equity_total_vals: list[float] = []
    equity_sleeve_vals: list[float] = []
    exposure_vals: list[float] = []

    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25

    for i, row in df.iterrows():
        price = row["close"]
        date = row["date"]

        if in_tactical and tactical_entry_idx is not None:
            hold = i - tactical_entry_idx
            should_exit, reason = _dual_exit(row, hold, cfg)
            if should_exit:
                sleeve_cash += tactical_shares * price
                trades.append(
                    Trade(
                        entry_date=df.loc[tactical_entry_idx, "date"],
                        exit_date=date,
                        entry_price=tactical_entry_price,
                        exit_price=price,
                        hold_days=hold,
                        return_pct=(price / tactical_entry_price - 1.0) * 100.0,
                        exit_reason=f"tactical_{reason}",
                    )
                )
                tactical_shares = 0.0
                in_tactical = False
                tactical_entry_idx = None
                last_tactical_exit_idx = i

        want_core = not pd.isna(row["ma200"]) and row["close"] > row["ma200"]

        if want_core and not in_core:
            target = min(core_cap, sleeve_cash)
            if target > 100:
                core_shares = target / price
                sleeve_cash -= target
                in_core = True
                trades.append(
                    Trade(
                        entry_date=date,
                        exit_date=date,
                        entry_price=price,
                        exit_price=price,
                        hold_days=0,
                        return_pct=0.0,
                        exit_reason="core_enter",
                    )
                )
        elif not want_core and in_core:
            sleeve_cash += (core_shares + dca_shares) * price
            if core_shares + dca_shares > 0:
                trades.append(
                    Trade(
                        entry_date=date,
                        exit_date=date,
                        entry_price=price,
                        exit_price=price,
                        hold_days=0,
                        return_pct=0.0,
                        exit_reason="core_exit_ma200",
                    )
                )
            core_shares = 0.0
            dca_shares = 0.0
            in_core = False
            tiers_fired.clear()

        if (
            not in_tactical
            and (i - last_tactical_exit_idx) > cfg.tactical_cooldown
            and _tactical_entry(df, i, row, cfg)
        ):
            amt = min(tactical_cap, sleeve_cash)
            if amt > 100:
                tactical_shares = amt / price
                sleeve_cash -= amt
                in_tactical = True
                tactical_entry_idx = i
                tactical_entry_price = price
                trades.append(
                    Trade(
                        entry_date=date,
                        exit_date=date,
                        entry_price=price,
                        exit_price=price,
                        hold_days=0,
                        return_pct=0.0,
                        exit_reason="tactical_enter",
                    )
                )

        stock_value = (core_shares + dca_shares + tactical_shares) * price
        sleeve_equity = sleeve_cash + reserve_cash + stock_value

        if sleeve_equity > sleeve_peak:
            sleeve_peak = sleeve_equity
            tiers_fired.clear()

        sleeve_dd_pct = (sleeve_equity / sleeve_peak - 1.0) * 100.0 if sleeve_peak > 0 else 0.0
        dca_dd_pct = sleeve_dd_pct
        if cfg.dca_on_index and not pd.isna(row["idx_dd_pct"]):
            dca_dd_pct = float(row["idx_dd_pct"])

        if (i - last_dca_idx) >= cfg.dca_cooldown_days and reserve_cash > 100:
            for ti, tier in enumerate(cfg.drawdown_tiers):
                if ti in tiers_fired:
                    continue
                if dca_dd_pct > tier.drawdown_pct:
                    continue
                if tier.min_vix > 0 and row["vix_close"] < tier.min_vix:
                    continue
                deploy = min(initial_reserve * tier.deploy_reserve_pct, reserve_cash)
                if deploy > 100:
                    dca_shares += deploy / price
                    reserve_cash -= deploy
                    tiers_fired.add(ti)
                    last_dca_idx = i
                    dca_events.append(
                        {
                            "date": str(date.date()),
                            "tier": ti + 1,
                            "drawdown_pct": round(dca_dd_pct, 2),
                            "amount": round(deploy, 0),
                            "vix": round(row["vix_close"], 2),
                            "price": round(price, 2),
                            "source": "index" if cfg.dca_on_index else "sleeve",
                        }
                    )
                    trades.append(
                        Trade(
                            entry_date=date,
                            exit_date=date,
                            entry_price=price,
                            exit_price=price,
                            hold_days=0,
                            return_pct=0.0,
                            exit_reason=f"dca_tier{ti + 1}",
                        )
                    )
                    break

        stock_value = (core_shares + dca_shares + tactical_shares) * price
        sleeve_equity = sleeve_cash + reserve_cash + stock_value
        total_equity = idle_cap + sleeve_equity

        equity_total_vals.append(total_equity)
        equity_sleeve_vals.append(sleeve_equity)
        exposure_vals.append(stock_value / cfg.total_capital * 100.0)

    dates = pd.DatetimeIndex(df["date"])
    equity_total = pd.Series(equity_total_vals, index=dates)
    equity_sleeve = pd.Series(equity_sleeve_vals, index=dates)
    exposure = pd.Series(exposure_vals, index=dates)

    tactical_rounds = [t for t in trades if t.hold_days > 0 and t.exit_reason.startswith("tactical_")]
    trade_returns = [t.return_pct for t in tactical_rounds]
    wins = sum(1 for r in trade_returns if r > 0)
    action_trades = [t for t in trades if t.hold_days > 0 or t.exit_reason.endswith("enter") or t.exit_reason.startswith("dca")]

    stats = {
        "total_return_pct": (equity_total.iloc[-1] / cfg.total_capital - 1.0) * 100.0,
        "sleeve_return_pct": (equity_sleeve.iloc[-1] / sleeve_cap - 1.0) * 100.0,
        "cagr_pct": ((equity_total.iloc[-1] / cfg.total_capital) ** (1.0 / years) - 1.0) * 100.0,
        "sleeve_cagr_pct": ((equity_sleeve.iloc[-1] / sleeve_cap) ** (1.0 / years) - 1.0) * 100.0,
        "max_drawdown_pct": (equity_total / equity_total.cummax() - 1.0).min() * 100.0,
        "sleeve_max_drawdown_pct": (equity_sleeve / equity_sleeve.cummax() - 1.0).min() * 100.0,
        "num_trades": len(action_trades),
        "tactical_rounds": len(tactical_rounds),
        "dca_count": len(dca_events),
        "trades_per_year": len(action_trades) / years if years > 0 else 0.0,
        "win_rate_pct": (wins / len(trade_returns) * 100.0) if trade_returns else 0.0,
        "avg_nasdaq_exposure_pct": float(exposure.mean()),
        "idle_capital_pct": (1.0 - cfg.nasdaq_weight) * 100.0,
        "nasdaq_weight_pct": cfg.nasdaq_weight * 100.0,
        "captured_2026_03": _captured_mar_2026(trades, dca_events),
        "mar_2026_tactical_return_pct": _mar_2026_tactical_return(trades),
    }

    return PortfolioResult(
        config=cfg,
        equity_total=equity_total,
        equity_sleeve=equity_sleeve,
        nasdaq_exposure_pct=exposure,
        trades=trades,
        stats=stats,
        dca_events=dca_events,
    )


def _captured_mar_2026(trades: list[Trade], dca_events: list[dict]) -> bool:
    t0 = pd.Timestamp("2026-03-15")
    t1 = pd.Timestamp("2026-04-10")
    for t in trades:
        if t0 <= t.entry_date <= t1 and (
            t.exit_reason == "tactical_enter"
            or (t.hold_days > 0 and t.exit_reason.startswith("tactical_"))
            or t.exit_reason.startswith("dca")
        ):
            return True
    for e in dca_events:
        d = pd.Timestamp(e["date"])
        if t0 <= d <= t1:
            return True
    return False


def _mar_2026_tactical_return(trades: list[Trade]) -> float | None:
    t0 = pd.Timestamp("2026-03-15")
    t1 = pd.Timestamp("2026-04-30")
    for t in trades:
        if t.hold_days > 0 and t.exit_reason.startswith("tactical_") and t0 <= t.entry_date <= t1:
            return t.return_pct
    return None


def baseline_config() -> PortfolioConfig:
    """Strict rules without relaxations."""
    return PortfolioConfig(
        total_capital=100_000.0,
        nasdaq_weight=0.40,
        reserve_weight=0.15,
        tactical_weight=0.25,
    )


def recommended_config() -> PortfolioConfig:
    """Default: ②+⑥ + 综合放宽 (VIX27, drop-1.5%, 20d DD 5%)."""
    return PortfolioConfig(
        total_capital=100_000.0,
        nasdaq_weight=0.40,
        reserve_weight=0.15,
        tactical_weight=0.25,
        vix_buy=27.0,
        nasdaq_drop_pct=-1.5,
        drawdown_20_min=-5.0,
        use_2day_window=True,
        allow_below_ma200=True,
    )


def search_portfolio_config(df: pd.DataFrame) -> list[PortfolioResult]:
    candidates: list[PortfolioResult] = []

    for nasdaq_w in (0.30, 0.35, 0.40, 0.45):
        for reserve_w in (0.12, 0.15, 0.18, 0.20):
            for tact_w in (0.20, 0.25, 0.30):
                if reserve_w + tact_w >= 0.55:
                    continue
                cfg = PortfolioConfig(
                    nasdaq_weight=nasdaq_w,
                    reserve_weight=reserve_w,
                    tactical_weight=tact_w,
                )
                result = backtest_portfolio(df, cfg)
                s = result.stats
                if s["trades_per_year"] > 7 or s["sleeve_cagr_pct"] < 10:
                    continue
                s["score"] = (
                    s["sleeve_cagr_pct"] * 0.50
                    + s["sleeve_return_pct"] * 0.10
                    + s["cagr_pct"] * 0.15
                    + s["sleeve_max_drawdown_pct"] * 0.15
                    + min(s["win_rate_pct"], 100) * 0.05
                )
                candidates.append(result)

    candidates.sort(key=lambda r: r.stats["score"], reverse=True)
    return candidates


if __name__ == "__main__":
    df = load_ohlcv_data()
    ranked = search_portfolio_config(df)
    best = ranked[0] if ranked else backtest_portfolio(df, recommended_config())
    s, c = best.stats, best.config
    print("=== 推荐 NASDAQ 仓位管理 ===")
    print(f"总资金 {c.total_capital:,.0f} | NASDAQ 占比 {c.nasdaq_weight*100:.0f}% | 空闲 {s['idle_capital_pct']:.0f}%")
    print(f"Sleeve 内: 核心 {c.core_weight*100:.0f}% | 战术 {c.tactical_weight*100:.0f}% | 补仓储备 {c.reserve_weight*100:.0f}%")
    print(f"NASDAQ sleeve 年化 {s['sleeve_cagr_pct']:.1f}% | 总组合年化 {s['cagr_pct']:.1f}%")
    print(f"sleeve 收益 {s['sleeve_return_pct']:.0f}% | 总收益 {s['total_return_pct']:.0f}%")
    print(f"回撤 sleeve/总 {s['sleeve_max_drawdown_pct']:.1f}% / {s['max_drawdown_pct']:.1f}%")
    print(f"交易 {s['trades_per_year']:.1f}次/年 | 战术 {s['tactical_rounds']} | 补仓 {s['dca_count']}次")
