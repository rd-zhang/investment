"""Multi-asset panic strategy engine: NASDAQ, SP500, CSI300, STAR50."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest_panic_strategy import Trade
from .portfolio_strategy import DrawdownTier, PortfolioConfig, PortfolioResult, backtest_portfolio

DATA_DIR = Path(__file__).resolve().parents[2] / "historical_data"
INITIAL_CAPITAL = 100_000.0
BH_WEIGHT = 0.75  # 底仓比例；战术 panic 层占 25%

ASSET_FILES = {
    "nasdaq": ("nasdaq100_10y.csv", True),
    "sp500": ("sp500_10y.csv", True),
    "csi300": ("csi300_10y.csv", False),
    "star50": ("start50_10y.csv", False),
}

ASSET_NAMES = {
    "nasdaq": "NASDAQ100",
    "sp500": "标普500",
    "csi300": "沪深300",
    "star50": "科创50",
}

# Optimized weights (2020-2026 hybrid search, ≥2 assets, max 45% each)
OPTIMAL_WEIGHTS: dict[str, float] = {
    "nasdaq": 0.45,
    "sp500": 0.45,
    "csi300": 0.00,
    "star50": 0.10,
}


@dataclass
class MultiPortfolioResult:
    weights: dict[str, float]
    asset_results: dict[str, PortfolioResult]
    equity_total: pd.Series
    stats: dict
    start_date: pd.Timestamp
    end_date: pd.Timestamp


def _read_ohlcv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["日期"], format="%Y-%m-%d")
    for col, out in [("收盘", "close"), ("开盘", "open"), ("高", "high"), ("低", "low")]:
        df[out] = df[col].astype(str).str.replace(",", "", regex=False).astype(float)
    if "交易量" in df.columns:
        volume = df["交易量"].astype(str).str.strip().str.replace(",", "", regex=False)
        multipliers = volume.str.extract(r"([KkMmBb万亿])$", expand=False).map(
            {
                "K": 1_000.0,
                "k": 1_000.0,
                "M": 1_000_000.0,
                "m": 1_000_000.0,
                "B": 1_000_000_000.0,
                "b": 1_000_000_000.0,
                "万": 10_000.0,
                "亿": 100_000_000.0,
            }
        )
        numeric = pd.to_numeric(volume.str.replace(r"[KkMmBb万亿]$", "", regex=True), errors="coerce")
        df["volume"] = numeric * multipliers.fillna(1.0)
    else:
        df["volume"] = np.nan
    df["pct"] = df["涨跌幅"].astype(str).str.replace("%", "", regex=False).astype(float)
    return df.sort_values("date").reset_index(drop=True)


_VIX_CACHE: pd.DataFrame | None = None
_DATA_CACHE: dict[str, pd.DataFrame] = {}
_RESULT_CACHE: dict[str, PortfolioResult] = {}


def load_vix() -> pd.DataFrame:
    global _VIX_CACHE
    if _VIX_CACHE is None:
        vix = _read_ohlcv(DATA_DIR / "vix_10y.csv")
        _VIX_CACHE = vix[["date", "close"]].rename(columns={"close": "vix_close"})
    return _VIX_CACHE


def load_asset(key: str) -> pd.DataFrame:
    if key not in _DATA_CACHE:
        filename, has_vix = ASSET_FILES[key]
        df = _read_ohlcv(DATA_DIR / filename)
        if has_vix:
            df = pd.merge(df, load_vix(), on="date", how="left")
        else:
            df["vix_close"] = np.nan
            df["realized_vol"] = df["pct"].rolling(20, min_periods=10).std() * np.sqrt(252)
            vol_med = df["realized_vol"].rolling(252, min_periods=60).median()
            df["vol_elevated"] = df["realized_vol"] > vol_med * 1.15
        _DATA_CACHE[key] = df
    return _DATA_CACHE[key]


def us_tactical_config() -> PortfolioConfig:
    return PortfolioConfig(
        total_capital=INITIAL_CAPITAL,
        nasdaq_weight=1.0,
        reserve_weight=0.12,
        tactical_weight=0.28,
        vix_buy=27.0,
        nasdaq_drop_pct=-1.5,
        drawdown_20_min=-5.0,
        use_2day_window=True,
        allow_below_ma200=True,
    )


def ashare_tactical_config() -> PortfolioConfig:
    return PortfolioConfig(
        total_capital=INITIAL_CAPITAL,
        nasdaq_weight=1.0,
        reserve_weight=0.12,
        tactical_weight=0.28,
        vix_buy=28.0,
        vix_sell=20.0,
        nasdaq_drop_pct=-3.0,
        drawdown_20_min=-7.0,
        use_2day_window=True,
        allow_below_ma200=True,
        tactical_min_hold=6,
        tactical_max_hold=45,
        tactical_cooldown=20,
        drawdown_tiers=(
            DrawdownTier(-12.0, 0.35, 0.0),
            DrawdownTier(-18.0, 0.35, 0.0),
            DrawdownTier(-25.0, 0.30, 0.0),
        ),
    )


def backtest_ashare(df: pd.DataFrame, cfg: PortfolioConfig) -> PortfolioResult:
    """A-share: no VIX — use realized-vol panic proxy on drop days only."""
    df2 = df.copy()
    vol_ok = df2["vol_elevated"].fillna(False)
    drop_ok = df2["pct"] <= cfg.nasdaq_drop_pct
    df2["vix_close"] = np.where(vol_ok, 32.0, 14.0)
    df2.loc[~drop_ok, "vix_close"] = np.minimum(df2.loc[~drop_ok, "vix_close"], 20.0)
    return backtest_portfolio(df2, cfg)


def run_asset_hybrid(key: str, bh_weight: float = BH_WEIGHT, use_cache: bool = True) -> PortfolioResult:
    """Buy-hold base + panic strategy capital on the tactical slice."""
    cache_key = f"{key}_hybrid_{bh_weight}"
    if use_cache and cache_key in _RESULT_CACHE:
        return _RESULT_CACHE[cache_key]

    df = load_asset(key)
    df_idx = df.set_index("date")
    bh_cap = INITIAL_CAPITAL * bh_weight
    tac_cap = INITIAL_CAPITAL * (1.0 - bh_weight)

    bh_eq = bh_cap * (df_idx["close"] / df_idx["close"].iloc[0])

    if key in ("nasdaq", "sp500"):
        cfg = replace(us_tactical_config(), total_capital=tac_cap, nasdaq_weight=1.0)
        tac = backtest_portfolio(df, cfg)
    else:
        cfg = replace(ashare_tactical_config(), total_capital=tac_cap, nasdaq_weight=1.0)
        tac = backtest_ashare(df, cfg)

    equity = bh_eq.add(tac.equity_total, fill_value=0)
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    dd = equity / equity.cummax() - 1.0
    tactical_rounds = tac.stats["tactical_rounds"]
    trade_returns = [
        t.return_pct
        for t in tac.trades
        if t.hold_days > 0 and t.exit_reason.startswith("tactical_")
    ]
    wins = sum(1 for r in trade_returns if r > 0)

    stats = {
        "total_return_pct": (equity.iloc[-1] / INITIAL_CAPITAL - 1.0) * 100.0,
        "sleeve_return_pct": (equity.iloc[-1] / INITIAL_CAPITAL - 1.0) * 100.0,
        "cagr_pct": ((equity.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0,
        "sleeve_cagr_pct": ((equity.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0) * 100.0,
        "max_drawdown_pct": dd.min() * 100.0,
        "sleeve_max_drawdown_pct": dd.min() * 100.0,
        "num_trades": tac.stats["num_trades"],
        "tactical_rounds": tactical_rounds,
        "dca_count": tac.stats["dca_count"],
        "trades_per_year": tac.stats["trades_per_year"],
        "win_rate_pct": (wins / len(trade_returns) * 100.0) if trade_returns else 0.0,
        "avg_nasdaq_exposure_pct": bh_weight * 100.0 + tac.stats.get("avg_nasdaq_exposure_pct", 0) * (1 - bh_weight) / 100.0 * 100,
        "bh_weight": bh_weight,
    }

    result = PortfolioResult(
        config=tac.config,
        equity_total=equity,
        equity_sleeve=equity,
        nasdaq_exposure_pct=tac.nasdaq_exposure_pct,
        trades=tac.trades,
        stats=stats,
        dca_events=tac.dca_events,
    )
    if use_cache:
        _RESULT_CACHE[cache_key] = result
    return result


def run_asset_backtest(key: str, use_cache: bool = True, mode: str = "hybrid") -> PortfolioResult:
    if mode == "hybrid":
        return run_asset_hybrid(key, use_cache=use_cache)
    if use_cache and key in _RESULT_CACHE:
        return _RESULT_CACHE[key]
    df = load_asset(key)
    if key in ("nasdaq", "sp500"):
        cfg = us_tactical_config()
        r = backtest_portfolio(df, cfg)
    else:
        r = backtest_ashare(df, ashare_tactical_config())
    if use_cache:
        _RESULT_CACHE[key] = r
    return r


def _normalize_equity_from(equity: pd.Series, start: str | None) -> pd.Series:
    if not start:
        return equity
    out = equity.loc[pd.Timestamp(start) :]
    if out.empty:
        return out
    return out / out.iloc[0] * INITIAL_CAPITAL


def combine_equity(weights: dict[str, float], start: str | None = None) -> pd.Series:
    """Combine precomputed unit backtests: portfolio = sum(w_i * equity_i)."""
    parts = []
    for key, w in weights.items():
        if w <= 0:
            continue
        eq = run_asset_backtest(key).equity_total * w
        parts.append(eq.rename(key))
    combined = pd.concat(parts, axis=1, sort=True).ffill().bfill()
    total = combined.sum(axis=1)
    return _normalize_equity_from(total, start)


def stats_from_equity(equity: pd.Series, weights: dict[str, float]) -> dict:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    dd = equity / equity.cummax() - 1.0
    ret = equity.iloc[-1] / INITIAL_CAPITAL - 1.0
    cagr = (equity.iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    tactical = sum(
        run_asset_backtest(k).stats["tactical_rounds"] * w for k, w in weights.items() if w > 0
    )
    tpy = sum(
        run_asset_backtest(k).stats["trades_per_year"] * w for k, w in weights.items() if w > 0
    )
    out = {
        "total_return_pct": ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "max_drawdown_pct": dd.min() * 100.0,
        "tactical_rounds": tactical,
        "trades_per_year": tpy,
        "years": years,
    }
    for k, w in weights.items():
        if w > 0:
            s = run_asset_backtest(k).stats
            out[f"{k}_cagr"] = s["sleeve_cagr_pct"]
            out[f"{k}_dd"] = s["sleeve_max_drawdown_pct"]
    return out


def backtest_multi(
    weights: dict[str, float],
    start: str | None = None,
) -> MultiPortfolioResult:
    equity = combine_equity(weights, start=start)
    stats = stats_from_equity(equity, weights)
    return MultiPortfolioResult(
        weights=weights,
        asset_results={k: run_asset_backtest(k) for k, w in weights.items() if w > 0},
        equity_total=equity,
        stats=stats,
        start_date=equity.index[0],
        end_date=equity.index[-1],
    )


def search_weights(
    keys: list[str],
    start: str = "2020-01-01",
    step: float = 0.10,
    min_assets: int = 2,
    max_single: float = 0.45,
) -> list[tuple[dict, dict, float]]:
    import itertools

    _RESULT_CACHE.clear()
    for k in keys:
        run_asset_backtest(k, mode="hybrid")

    candidates: list[tuple[dict, dict, float]] = []
    grid = np.arange(0.0, 1.0 + step / 2, step)

    for combo in itertools.product(grid, repeat=len(keys)):
        if abs(sum(combo) - 1.0) > 0.001:
            continue
        weights = dict(zip(keys, combo))
        active = [w for w in combo if w >= 0.05]
        if len(active) < min_assets:
            continue
        if max(combo) > max_single:
            continue
        equity = combine_equity(weights, start=start)
        stats = stats_from_equity(equity, weights)
        if stats["max_drawdown_pct"] < -35:
            continue
        score = stats["cagr_pct"] * 0.75 + stats["max_drawdown_pct"] * 0.25
        candidates.append((weights, stats, score))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates


def buy_hold_multi(weights: dict[str, float], start: str = "2020-01-01") -> dict:
    parts = []
    for key, w in weights.items():
        if w <= 0:
            continue
        df = load_asset(key)
        eq = INITIAL_CAPITAL * w * (df.set_index("date")["close"] / df["close"].iloc[0])
        parts.append(eq.rename(key))
    total = pd.concat(parts, axis=1, sort=True).ffill().bfill().sum(axis=1)
    total = _normalize_equity_from(total, start)
    years = (total.index[-1] - total.index[0]).days / 365.25
    cagr = (total.iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
    dd = (total / total.cummax() - 1).min()
    return {
        "cagr_pct": cagr * 100,
        "max_drawdown_pct": dd * 100,
        "total_return_pct": (total.iloc[-1] / INITIAL_CAPITAL - 1) * 100,
        "equity": total,
    }


if __name__ == "__main__":
    _RESULT_CACHE.clear()
    print("单资产策略 (75%持有 + 25% panic战术)...")
    for key in ASSET_FILES:
        r = run_asset_hybrid(key)
        s = r.stats
        df = load_asset(key)
        years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
        bh_cagr = ((df["close"].iloc[-1] / df["close"].iloc[0]) ** (1 / years) - 1) * 100
        print(
            f"  {ASSET_NAMES[key]:8} 混合年化{s['sleeve_cagr_pct']:5.1f}%  "
            f"(BH {bh_cagr:5.1f}%)  回撤{s['sleeve_max_drawdown_pct']:6.1f}%  "
            f"战术{s['tactical_rounds']:2d} 胜率{s['win_rate_pct']:3.0f}%"
        )

    print("\n搜索多资产权重 (2020-2026, ≥2资产, 单资产≤45%)...")
    ranked = search_weights(list(ASSET_FILES.keys()), start="2020-01-01", step=0.05)
    best_w, best_s, sc = ranked[0]
    print(f"最优 (得分{sc:.1f}): 年化{best_s['cagr_pct']:.1f}% 回撤{best_s['max_drawdown_pct']:.1f}%")
    for k, w in best_w.items():
        if w > 0:
            print(f"  {ASSET_NAMES[k]}: {w*100:.0f}%")

    bh = buy_hold_multi(best_w, "2020-01-01")
    print(f"\n对比买入持有(同权重): 年化{bh['cagr_pct']:.1f}% 回撤{bh['max_drawdown_pct']:.1f}%")
    print("\nTop 5 权重组合:")
    for wts, st, sc2 in ranked[:5]:
        parts = " | ".join(f"{ASSET_NAMES[k]}{v*100:.0f}%" for k, v in wts.items() if v > 0)
        print(f"  {parts}  → 年化{st['cagr_pct']:.1f}% 回撤{st['max_drawdown_pct']:.1f}%")
