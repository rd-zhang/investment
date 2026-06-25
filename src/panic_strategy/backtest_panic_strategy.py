#!/usr/bin/env python3
"""NASDAQ100 + VIX panic-buy backtest.

Entry: NASDAQ daily drop + VIX above buy threshold.
Exit: VIX falls below sell threshold (with min/max hold days).
Goal: ~1-5 trades/year, solid win rate, controlled drawdown.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "historical_data"
INITIAL_CAPITAL = 100_000.0


@dataclass(frozen=True)
class StrategyParams:
    vix_buy_threshold: float
    nasdaq_drop_pct: float
    vix_sell_threshold: float
    min_hold_days: int
    max_hold_days: int
    cooldown_days: int


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    hold_days: int
    return_pct: float
    exit_reason: str


def load_merged_data() -> pd.DataFrame:
    def read_csv(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["日期"], format="%Y-%m-%d")
        for col in ["收盘", "开盘", "高", "低"]:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .astype(float)
            )
        df["pct"] = (
            df["涨跌幅"]
            .astype(str)
            .str.replace("%", "", regex=False)
            .astype(float)
        )
        return df

    nasdaq = read_csv(DATA_DIR / "nasdaq100_10y.csv")
    vix = read_csv(DATA_DIR / "vix_10y.csv")

    merged = pd.merge(
        nasdaq[["date", "收盘", "pct"]].rename(
            columns={"收盘": "nasdaq_close", "pct": "nasdaq_pct"}
        ),
        vix[["date", "收盘"]].rename(columns={"收盘": "vix_close"}),
        on="date",
        how="inner",
    ).sort_values("date").reset_index(drop=True)

    return merged


def backtest(df: pd.DataFrame, params: StrategyParams) -> dict:
    cash = INITIAL_CAPITAL
    shares = 0.0
    in_position = False
    entry_idx: int | None = None
    last_exit_idx = -params.cooldown_days - 1

    trades: list[Trade] = []
    equity_curve: list[float] = []
    dates: list[pd.Timestamp] = []

    for i, row in df.iterrows():
        price = row["nasdaq_close"]
        vix = row["vix_close"]
        date = row["date"]

        if in_position and entry_idx is not None:
            hold_days = i - entry_idx
            should_exit = False
            reason = ""

            if hold_days >= params.min_hold_days and vix <= params.vix_sell_threshold:
                should_exit = True
                reason = "vix_below_sell"
            elif hold_days >= params.max_hold_days:
                should_exit = True
                reason = "max_hold"

            if should_exit:
                cash = shares * price
                entry_price = df.loc[entry_idx, "nasdaq_close"]
                trades.append(
                    Trade(
                        entry_date=df.loc[entry_idx, "date"],
                        exit_date=date,
                        entry_price=entry_price,
                        exit_price=price,
                        hold_days=hold_days,
                        return_pct=(price / entry_price - 1.0) * 100.0,
                        exit_reason=reason,
                    )
                )
                shares = 0.0
                in_position = False
                entry_idx = None
                last_exit_idx = i

        if not in_position:
            cooldown_ok = (i - last_exit_idx) > params.cooldown_days
            panic_day = row["nasdaq_pct"] <= params.nasdaq_drop_pct
            vix_high = vix >= params.vix_buy_threshold

            if cooldown_ok and panic_day and vix_high:
                shares = cash / price
                cash = 0.0
                in_position = True
                entry_idx = i

        equity = cash + shares * price
        equity_curve.append(equity)
        dates.append(date)

    equity_series = pd.Series(equity_curve, index=pd.DatetimeIndex(dates))
    total_return = equity_series.iloc[-1] / INITIAL_CAPITAL - 1.0

    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    cagr = (equity_series.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0

    rolling_max = equity_series.cummax()
    drawdown = equity_series / rolling_max - 1.0
    max_drawdown = drawdown.min()

    trade_returns = [t.return_pct for t in trades]
    win_rate = (
        sum(1 for r in trade_returns if r > 0) / len(trade_returns)
        if trade_returns
        else 0.0
    )
    trades_per_year = len(trades) / years if years > 0 else 0.0

    return {
        "params": params,
        "trades": trades,
        "equity": equity_series,
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
        "win_rate_pct": win_rate * 100.0,
        "num_trades": len(trades),
        "trades_per_year": trades_per_year,
        "avg_trade_return_pct": np.mean(trade_returns) if trade_returns else 0.0,
        "median_trade_return_pct": np.median(trade_returns) if trade_returns else 0.0,
    }


def buy_and_hold_benchmark(df: pd.DataFrame) -> dict:
    start = df["nasdaq_close"].iloc[0]
    end = df["nasdaq_close"].iloc[-1]
    total_return = (end / start - 1.0) * 100.0
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    cagr = ((end / start) ** (1.0 / years) - 1.0) * 100.0

    equity = INITIAL_CAPITAL * (df["nasdaq_close"] / start)
    drawdown = equity / equity.cummax() - 1.0

    return {
        "total_return_pct": total_return,
        "cagr_pct": cagr,
        "max_drawdown_pct": drawdown.min() * 100.0,
    }


def search_best_params(df: pd.DataFrame) -> list[dict]:
    grid = {
        "vix_buy_threshold": [28.0, 30.0, 32.0, 35.0, 38.0],
        "nasdaq_drop_pct": [-2.0, -2.5, -3.0, -3.5, -4.0],
        "vix_sell_threshold": [18.0, 20.0, 22.0, 24.0],
        "min_hold_days": [3, 5, 10],
        "max_hold_days": [45, 60, 90, 120],
        "cooldown_days": [30, 45, 60, 90],
    }

    keys = list(grid.keys())
    results: list[dict] = []

    for values in itertools.product(*(grid[k] for k in keys)):
        params = StrategyParams(**dict(zip(keys, values)))
        if params.vix_sell_threshold >= params.vix_buy_threshold:
            continue
        if params.min_hold_days >= params.max_hold_days:
            continue

        result = backtest(df, params)
        tpy = result["trades_per_year"]
        if 1.0 <= tpy <= 5.0 and result["num_trades"] >= 8:
            score = (
                result["win_rate_pct"] * 0.35
                + result["avg_trade_return_pct"] * 0.25
                + result["cagr_pct"] * 0.20
                + result["max_drawdown_pct"] * 0.20
            )
            result["score"] = score
            results.append(result)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def print_params(params: StrategyParams) -> None:
    print(
        f"  VIX买入阈值 >= {params.vix_buy_threshold:.0f} | "
        f"NASDAQ日跌幅 <= {params.nasdaq_drop_pct:.1f}% | "
        f"VIX卖出阈值 <= {params.vix_sell_threshold:.0f}"
    )
    print(
        f"  最短持有 {params.min_hold_days} 天 | "
        f"最长持有 {params.max_hold_days} 天 | "
        f"冷却期 {params.cooldown_days} 天"
    )


def print_trades(trades: list[Trade]) -> None:
    print("\n交易明细:")
    print(f"{'买入日':<12} {'卖出日':<12} {'持有':>4} {'收益%':>8} {'退出原因'}")
    print("-" * 58)
    for t in trades:
        print(
            f"{t.entry_date.date()} {t.exit_date.date()} "
            f"{t.hold_days:>4d} {t.return_pct:>8.2f} {t.exit_reason}"
        )


def main() -> None:
    df = load_merged_data()
    print("=" * 64)
    print("NASDAQ100 + VIX 恐慌买入策略回测")
    print("=" * 64)
    print(
        f"数据区间: {df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()} "
        f"({len(df)} 个交易日)"
    )

    benchmark = buy_and_hold_benchmark(df)
    print("\n基准 (买入并持有 NASDAQ100):")
    print(f"  总收益: {benchmark['total_return_pct']:.2f}%")
    print(f"  年化:   {benchmark['cagr_pct']:.2f}%")
    print(f"  最大回撤: {benchmark['max_drawdown_pct']:.2f}%")

    print("\n正在搜索参数 (目标: 每年 1-5 次交易)...")
    candidates = search_best_params(df)

    if not candidates:
        print("未找到满足频率约束的参数组合，使用默认推荐参数。")
        best = backtest(
            df,
            StrategyParams(
                vix_buy_threshold=32.0,
                nasdaq_drop_pct=-3.0,
                vix_sell_threshold=22.0,
                min_hold_days=5,
                max_hold_days=90,
                cooldown_days=60,
            ),
        )
    else:
        best = candidates[0]
        print(f"共找到 {len(candidates)} 组候选参数，展示最优一组。\n")

    params = best["params"]
    print("推荐策略规则:")
    print_params(params)

    print("\n回测结果:")
    print(f"  交易次数:     {best['num_trades']}")
    print(f"  年均交易:     {best['trades_per_year']:.2f} 次/年")
    print(f"  胜率:         {best['win_rate_pct']:.1f}%")
    print(f"  单笔均收益:   {best['avg_trade_return_pct']:.2f}%")
    print(f"  单笔中位收益: {best['median_trade_return_pct']:.2f}%")
    print(f"  策略总收益:   {best['total_return_pct']:.2f}%")
    print(f"  策略年化:     {best['cagr_pct']:.2f}%")
    print(f"  最大回撤:     {best['max_drawdown_pct']:.2f}%")

    print_trades(best["trades"])

    if len(candidates) >= 3:
        print("\n备选参数 Top 3:")
        for idx, r in enumerate(candidates[:3], start=1):
            p = r["params"]
            print(
                f"\n#{idx} 年均{r['trades_per_year']:.1f}次 | "
                f"胜率{r['win_rate_pct']:.0f}% | "
                f"回撤{r['max_drawdown_pct']:.1f}% | "
                f"年化{r['cagr_pct']:.1f}%"
            )
            print_params(p)

    print("\n策略逻辑说明:")
    print("  1. 空仓且过了冷却期后，若当日 NASDAQ 大跌且 VIX 高企，收盘全仓买入。")
    print("  2. 持仓期间，VIX 回落到卖出阈值以下且已满足最短持有期 → 卖出。")
    print("  3. 若 VIX 迟迟不降，达到最长持有天数强制卖出。")
    print("  4. 每次卖出后进入冷却期，避免频繁交易。")


if __name__ == "__main__":
    main()
