"""Strategy definitions and backtest engine for NASDAQ100 + VIX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .backtest_panic_strategy import INITIAL_CAPITAL, Trade


@dataclass
class StrategyResult:
    key: str
    name: str
    description: str
    trades: list[Trade]
    equity: pd.Series
    stats: dict
    params: object | None = None


def load_ohlcv_data() -> pd.DataFrame:
    def read_csv(path: str) -> pd.DataFrame:
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["日期"], format="%Y-%m-%d")
        rename = {"收盘": "close", "开盘": "open", "高": "high", "低": "low"}
        for old, new in rename.items():
            df[new] = (
                df[old].astype(str).str.replace(",", "", regex=False).astype(float)
            )
        df["pct"] = (
            df["涨跌幅"].astype(str).str.replace("%", "", regex=False).astype(float)
        )
        return df

    import pathlib

    base = pathlib.Path(__file__).resolve().parents[2] / "historical_data"
    nasdaq = read_csv(base / "nasdaq100_10y.csv")
    vix = read_csv(base / "vix_10y.csv")

    merged = pd.merge(
        nasdaq[["date", "open", "high", "low", "close", "pct"]],
        vix[["date", "close"]].rename(columns={"close": "vix_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    merged["ma200"] = merged["close"].rolling(200, min_periods=200).mean()
    merged["high_20"] = merged["close"].rolling(20, min_periods=20).max()
    merged["drawdown_20_pct"] = (merged["close"] / merged["high_20"] - 1.0) * 100.0

    delta = merged["close"].diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    merged["rsi14"] = 100 - (100 / (1 + rs))

    return merged


def compute_stats(equity: pd.Series, trades: list[Trade], years: float) -> dict:
    total_return = equity.iloc[-1] / INITIAL_CAPITAL - 1.0
    cagr = (equity.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    drawdown = equity / equity.cummax() - 1.0
    trade_returns = [t.return_pct for t in trades]
    wins = sum(1 for r in trade_returns if r > 0)
    return {
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": drawdown.min() * 100.0,
        "num_trades": len(trades),
        "trades_per_year": len(trades) / years if years > 0 else 0.0,
        "win_rate_pct": (wins / len(trades) * 100.0) if trades else 0.0,
        "avg_trade_return_pct": float(np.mean(trade_returns)) if trade_returns else 0.0,
    }


def _run_signal_backtest(
    df: pd.DataFrame,
    entry_fn: Callable[[pd.Series, int, bool], bool],
    exit_fn: Callable[[pd.Series, int, int, float], tuple[bool, str]],
    cooldown_days: int = 0,
) -> tuple[list[Trade], pd.Series]:
    cash = INITIAL_CAPITAL
    shares = 0.0
    in_position = False
    entry_idx: int | None = None
    entry_price = 0.0
    last_exit_idx = -cooldown_days - 1
    trades: list[Trade] = []
    equity_vals: list[float] = []

    for i, row in df.iterrows():
        price = row["close"]

        if in_position and entry_idx is not None:
            should_exit, reason = exit_fn(row, i, entry_idx, entry_price)
            if should_exit:
                trades.append(
                    Trade(
                        entry_date=df.loc[entry_idx, "date"],
                        exit_date=row["date"],
                        entry_price=entry_price,
                        exit_price=price,
                        hold_days=i - entry_idx,
                        return_pct=(price / entry_price - 1.0) * 100.0,
                        exit_reason=reason,
                    )
                )
                cash = shares * price
                shares = 0.0
                in_position = False
                entry_idx = None
                last_exit_idx = i

        if not in_position and (i - last_exit_idx) > cooldown_days:
            if entry_fn(row, i, in_position):
                shares = cash / price
                cash = 0.0
                in_position = True
                entry_idx = i
                entry_price = price

        equity_vals.append(cash + shares * price)

    equity = pd.Series(equity_vals, index=pd.DatetimeIndex(df["date"]))
    return trades, equity


def _run_regime_backtest(
    df: pd.DataFrame,
    in_market_fn: Callable[[pd.Series], bool],
) -> tuple[list[Trade], pd.Series]:
    cash = INITIAL_CAPITAL
    shares = 0.0
    in_position = False
    entry_idx: int | None = None
    entry_price = 0.0
    trades: list[Trade] = []
    equity_vals: list[float] = []

    for i, row in df.iterrows():
        price = row["close"]
        want_position = in_market_fn(row)

        if in_position and not want_position and entry_idx is not None:
            trades.append(
                Trade(
                    entry_date=df.loc[entry_idx, "date"],
                    exit_date=row["date"],
                    entry_price=entry_price,
                    exit_price=price,
                    hold_days=i - entry_idx,
                    return_pct=(price / entry_price - 1.0) * 100.0,
                    exit_reason="regime_exit",
                )
            )
            cash = shares * price
            shares = 0.0
            in_position = False
            entry_idx = None
        elif not in_position and want_position:
            shares = cash / price
            cash = 0.0
            in_position = True
            entry_idx = i
            entry_price = price

        equity_vals.append(cash + shares * price)

    equity = pd.Series(equity_vals, index=pd.DatetimeIndex(df["date"]))
    return trades, equity


def run_dual_signal_strategy(df: pd.DataFrame) -> StrategyResult:
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25

    # Dual signal panic
    def dual_entry(row: pd.Series, i: int, in_pos: bool) -> bool:
        if pd.isna(row["ma200"]):
            return False
        trend_ok = row["close"] >= row["ma200"] * 0.92
        return (
            row["pct"] <= -2.0
            and row["vix_close"] >= 28.0
            and row["drawdown_20_pct"] <= -6.0
            and trend_ok
        )

    def dual_exit(row: pd.Series, i: int, entry_idx: int, entry_price: float) -> tuple[bool, str]:
        hold = i - entry_idx
        if hold >= 10 and row["vix_close"] <= 22.0:
            return True, "vix_below_sell"
        if hold >= 120:
            return True, "max_hold"
        return False, ""

    dual_trades, dual_equity = _run_signal_backtest(df, dual_entry, dual_exit, cooldown_days=45)
    return StrategyResult(
        key="dual_signal",
        name="双信号确认",
        description="日跌≤-2% + VIX≥28 + 20日回撤≥6% + 价不低于200日均线8%；VIX≤22卖出",
        trades=dual_trades,
        equity=dual_equity,
        stats=compute_stats(dual_equity, dual_trades, years),
    )


def run_buy_hold_benchmark(df: pd.DataFrame) -> StrategyResult:
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    start_price = df["close"].iloc[0]
    bh_equity = INITIAL_CAPITAL * (df["close"] / start_price)
    bh_equity.index = pd.DatetimeIndex(df["date"])
    bh_trade = Trade(
        entry_date=df["date"].iloc[0],
        exit_date=df["date"].iloc[-1],
        entry_price=start_price,
        exit_price=df["close"].iloc[-1],
        hold_days=len(df) - 1,
        return_pct=(df["close"].iloc[-1] / start_price - 1.0) * 100.0,
        exit_reason="hold",
    )
    return StrategyResult(
        key="buy_hold",
        name="买入持有(基准)",
        description="首日全仓买入 NASDAQ100 并持有至今",
        trades=[bh_trade],
        equity=bh_equity,
        stats=compute_stats(bh_equity, [bh_trade], years),
    )


def run_ma200_trend_strategy(df: pd.DataFrame) -> StrategyResult:
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25

    def in_market(row: pd.Series) -> bool:
        return not pd.isna(row["ma200"]) and row["close"] > row["ma200"]

    trades, equity = _run_regime_backtest(df, in_market)
    return StrategyResult(
        key="ma200_trend",
        name="200日均线趋势",
        description="收盘价在200日均线上方持有，跌破200日均线空仓",
        trades=trades,
        equity=equity,
        stats=compute_stats(equity, trades, years),
    )


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    tmp = df.set_index("date")
    agg: dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "vix_close": "last",
    }
    if "ma200" in tmp.columns:
        agg["ma200"] = "last"
    ohlc = tmp.resample(rule).agg(agg).dropna(subset=["close"])
    return ohlc.reset_index()
