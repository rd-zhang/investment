#!/usr/bin/env python3
"""Generate holding-period return heatmaps from standalone 2000+ price data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
HEATMAP_DATA_DIR = ROOT / "heatmap_data"
PRICE_DIR = HEATMAP_DATA_DIR / "prices"
RETURN_DIR = HEATMAP_DATA_DIR / "returns"
OUTPUT = ROOT / "report" / "global_asset_holding_period_heatmap_report.html"
START_DATE = "2000-01-01"
START_YEAR = pd.Timestamp(START_DATE).year


@dataclass(frozen=True)
class Asset:
    key: str
    name: str
    yahoo_symbols: tuple[str, ...]
    fallback_file: str | None = None


ASSETS = [
    Asset("nasdaq100", "NASDAQ100", ("^NDX",), "nasdaq100_10y.csv"),
    Asset("sp500", "标普500", ("^GSPC",), "sp500_10y.csv"),
    Asset("csi300", "沪深300", ("510300.SS", "159919.SZ", "000300.SS"), "csi300_10y.csv"),
    Asset("star50", "科创50", ("588080.SS", "588000.SS", "000688.SS"), "start50_10y.csv"),
    Asset("chinext_etf", "创业板ETF(159915)", ("159915.SZ",), "159915_10y.csv"),
    Asset("gold", "黄金", ("GC=F", "GLD", "IAU")),
    Asset("china_treasury_etf", "中国国债ETF", ("511010.SS", "511260.SS", "511090.SS")),
    Asset("us_treasury_etf", "美债ETF", ("TLT", "IEF", "SHY")),
    Asset("nikkei225", "日经225", ("^N225", "EWJ")),
    Asset("kospi", "韩国KOSPI", ("^KS11", "EWY")),
    Asset("europe_equity", "欧洲股票", ("VGK", "FEZ")),
    Asset("vietnam_equity", "越南股市", ("VNM",)),
    Asset("india_nifty50", "印度NIFTY50", ("^NSEI", "INDA")),
    Asset("global_equity", "全球股票", ("VT", "ACWI")),
]


def _unix_timestamp(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp())


def _fetch_yahoo_price(symbol: str, start_date: str = START_DATE) -> pd.DataFrame:
    period1 = _unix_timestamp(start_date)
    period2 = int(time.time())
    encoded_symbol = quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_symbol}"
        f"?period1={period1}&period2={period2}&interval=1d&events=history"
    )
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result.get("timestamp", [])
    quote_data = result["indicators"]["quote"][0]
    adjclose_data = result["indicators"].get("adjclose", [{}])[0]
    closes = adjclose_data.get("adjclose") or quote_data["close"]

    rows = []
    for ts, close in zip(timestamps, closes, strict=False):
        if close is None:
            continue
        rows.append(
            {
                "date": pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d"),
                "close": float(close),
                "source": "yahoo",
                "symbol": symbol,
            }
        )
    if not rows:
        raise RuntimeError(f"No price data returned for {symbol}.")
    return pd.DataFrame(rows)


def _read_historical_price(asset: Asset) -> pd.DataFrame | None:
    if not asset.fallback_file:
        return None
    path = ROOT / "historical_data" / asset.fallback_file
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(df["日期"]),
            "close": pd.to_numeric(
                df["收盘"].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            ),
            "source": "historical_data",
            "symbol": asset.fallback_file,
        }
    )
    rows = rows[rows["close"] > 0].sort_values("date").reset_index(drop=True)
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    return pd.DataFrame(rows)


def _price_path(asset: Asset) -> Path:
    return PRICE_DIR / f"{asset.key}.csv"


def _return_path(asset: Asset) -> Path:
    return RETURN_DIR / f"{asset.key}_holding_returns.csv"


def _load_or_refresh_price(asset: Asset) -> pd.DataFrame:
    path = _price_path(asset)
    candidates = []
    try:
        for symbol in asset.yahoo_symbols:
            try:
                fetched = _fetch_yahoo_price(symbol)
                candidates.append(fetched)
            except Exception as exc:
                print(f"warn: fetch failed for {asset.name} {symbol}: {exc}")

        fallback = _read_historical_price(asset)
        if fallback is not None and not fallback.empty:
            candidates.append(fallback)

        if not candidates:
            raise RuntimeError(f"No usable price source for {asset.name}.")

        df = max(
            candidates,
            key=lambda item: (
                pd.to_datetime(item["date"]).max() - pd.to_datetime(item["date"]).min(),
                len(item),
            ),
        )
        PRICE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except Exception as exc:
        if not path.exists():
            raise
        print(f"warn: refresh failed for {asset.name}, using cached {path.name}: {exc}")
        df = pd.read_csv(path, encoding="utf-8-sig")

    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df[["date", "close"]]


def _first_trading_days_by_year(df: pd.DataFrame) -> pd.DataFrame:
    yearly = df.copy()
    yearly["year"] = yearly["date"].dt.year
    return yearly.groupby("year", as_index=False).first()


def _exit_row_on_or_after(df: pd.DataFrame, target_date: pd.Timestamp) -> pd.Series | None:
    pos = df["date"].searchsorted(target_date, side="left")
    if pos >= len(df):
        return None
    return df.iloc[pos]


def holding_period_returns(
    df: pd.DataFrame,
    start_year: int = START_YEAR,
) -> pd.DataFrame:
    entries = _first_trading_days_by_year(df)
    max_hold_years = pd.Timestamp.today().year - start_year
    hold_years = list(range(1, max_hold_years + 1))
    entry_years = list(range(start_year, pd.Timestamp.today().year + 1))

    records = []
    by_year = {int(row["year"]): row for _, row in entries.iterrows()}
    for year in entry_years:
        entry = by_year.get(year)
        for hold in hold_years:
            if entry is None:
                records.append(
                    {
                        "buy_year": year,
                        "hold_years": hold,
                        "buy_date": "",
                        "sell_date": "",
                        "buy_price": None,
                        "sell_price": None,
                        "return_pct": None,
                        "status": "no_entry_data",
                    }
                )
                continue

            buy_date = pd.Timestamp(entry["date"])
            buy_price = float(entry["close"])
            target_date = buy_date + pd.DateOffset(years=hold)
            exit_row = _exit_row_on_or_after(df, target_date)
            if exit_row is None:
                records.append(
                    {
                        "buy_year": year,
                        "hold_years": hold,
                        "buy_date": buy_date.strftime("%Y-%m-%d"),
                        "sell_date": "",
                        "buy_price": buy_price,
                        "sell_price": None,
                        "return_pct": None,
                        "status": "insufficient_exit_data",
                    }
                )
                continue

            sell_date = pd.Timestamp(exit_row["date"])
            sell_price = float(exit_row["close"])
            total_return_pct = (sell_price / buy_price - 1.0) * 100.0
            years_held = (sell_date - buy_date).days / 365.25
            annualized_return_pct = (
                (sell_price / buy_price) ** (1.0 / years_held) - 1.0
            ) * 100.0 if years_held > 0 else None
            records.append(
                {
                    "buy_year": year,
                    "hold_years": hold,
                    "buy_date": buy_date.strftime("%Y-%m-%d"),
                    "sell_date": sell_date.strftime("%Y-%m-%d"),
                    "buy_price": buy_price,
                    "sell_price": sell_price,
                    "total_return_pct": total_return_pct,
                    "annualized_return_pct": annualized_return_pct,
                    "status": "ok",
                }
            )
    return pd.DataFrame(records)


def save_holding_period_returns(asset: Asset, returns: pd.DataFrame) -> None:
    RETURN_DIR.mkdir(parents=True, exist_ok=True)
    returns.to_csv(_return_path(asset), index=False, encoding="utf-8-sig")


def matrix_from_returns(returns: pd.DataFrame) -> tuple[list[int], list[int], list[list[float | None]], list[list[str]]]:
    entry_years = sorted(returns["buy_year"].astype(int).unique().tolist())
    hold_years = sorted(returns["hold_years"].astype(int).unique().tolist())

    z: list[list[float | None]] = []
    hover: list[list[str]] = []
    for hold in hold_years:
        row: list[float | None] = []
        hover_row: list[str] = []
        for year in entry_years:
            rec = returns[(returns["buy_year"] == year) & (returns["hold_years"] == hold)].iloc[0]
            if rec["status"] != "ok" or pd.isna(rec["annualized_return_pct"]):
                row.append(None)
                hover_row.append(
                    f"买入年: {year}<br>"
                    f"持有: {hold}年<br>"
                    "数据不足"
                )
                continue

            annualized_return_pct = float(rec["annualized_return_pct"])
            total_return_pct = float(rec["total_return_pct"])
            row.append(annualized_return_pct)
            hover_row.append(
                f"买入年: {year}<br>"
                f"持有: {hold}年<br>"
                f"买入日: {rec['buy_date']}<br>"
                f"卖出日: {rec['sell_date']}<br>"
                f"买入价: {float(rec['buy_price']):,.2f}<br>"
                f"卖出价: {float(rec['sell_price']):,.2f}<br>"
                f"年化收益率: {annualized_return_pct:.1f}%<br>"
                f"区间总收益率: {total_return_pct:.1f}%"
            )
        z.append(row)
        hover.append(hover_row)

    return entry_years, hold_years, z, hover


def _max_abs_return(matrices: list[list[list[float | None]]]) -> float:
    values = [
        abs(v)
        for matrix in matrices
        for row in matrix
        for v in row
        if v is not None and pd.notna(v)
    ]
    return max(values) if values else 100.0


def build_figure(asset_matrices: dict[str, tuple[Asset, str, list[int], list[int], list[list[float | None]], list[list[str]]]]) -> go.Figure:
    cols = 1 if len(asset_matrices) >= 10 else 2
    rows = (len(asset_matrices) + cols - 1) // cols
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[
            f"{asset.name} ({symbol})" if symbol else asset.name
            for asset, symbol, *_ in asset_matrices.values()
        ],
        horizontal_spacing=0.08,
        vertical_spacing=0.035,
    )

    max_abs = _max_abs_return([matrix for _, _, _, _, matrix, _ in asset_matrices.values()])
    max_abs = max(max_abs, 20.0)

    for i, (asset, _symbol, entry_years, hold_years, z, hover) in enumerate(asset_matrices.values(), 1):
        row = (i - 1) // cols + 1
        col = (i - 1) % cols + 1
        text = [
            ["" if v is None or pd.isna(v) else f"{v:.0f}%" for v in values]
            for values in z
        ]
        fig.add_trace(
            go.Heatmap(
                x=entry_years,
                y=hold_years,
                z=z,
                text=text,
                customdata=hover,
                texttemplate="%{text}",
                textfont=dict(size=12),
                hovertemplate="%{customdata}<extra></extra>",
                coloraxis="coloraxis",
                xgap=1,
                ygap=1,
            ),
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text="买入年份", tickmode="linear", dtick=1, row=row, col=col)
        fig.update_yaxes(title_text="持有年数", tickmode="linear", dtick=1, autorange="reversed", row=row, col=col)

    fig.update_layout(
        title="不同买入年份与持有年限对应的年化收益率热力图",
        height=max(820, rows * 560),
        width=1500 if cols == 1 else 1700,
        template="plotly_white",
        font=dict(size=14),
        coloraxis=dict(
            colorscale=[
                [0.0, "#16a34a"],
                [0.5, "#f8fafc"],
                [1.0, "#dc2626"],
            ],
            cmin=-max_abs,
            cmax=max_abs,
            colorbar=dict(title="年化收益率"),
        ),
        margin=dict(l=90, r=100, t=100, b=70),
    )
    fig.update_annotations(font_size=18)
    return fig


def build_html(fig: go.Figure, ranges: list[str]) -> str:
    chart = fig.to_html(full_html=False, include_plotlyjs=False, div_id="holding-period-heatmap")
    range_items = "".join(f"<li>{item}</li>" for item in ranges)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>持有年限年化收益率热力图</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;background:#f4f6f9;margin:0;padding:24px;line-height:1.7;color:#111827}}
.card{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
h1{{margin:0 0 8px}} h2{{margin-top:0;color:#2563eb}}
.note{{color:#475569;font-size:.95rem}}
#holding-period-heatmap{{overflow-x:auto}}
</style>
</head>
<body>
<div class="card">
<h1>持有年限年化收益率热力图</h1>
<p class="note">
横轴为买入年份，纵轴为持有年数。每个格子表示在该年份第一个交易日买入单位价格 ETF/指数，
持有指定年数后在目标日期之后的第一个交易日卖出的年化收益率。红色为正收益，绿色为负收益。
鼠标悬浮可查看区间总收益率。
数据单独存放在 <code>heatmap_data/prices/</code> 和 <code>heatmap_data/returns/</code>。
</p>
<ul class="note">
{range_items}
</ul>
</div>
<div class="card">
{chart}
</div>
</body>
</html>"""


def main() -> None:
    asset_matrices = {}
    ranges = []
    for asset in ASSETS:
        df = _load_or_refresh_price(asset)
        returns = holding_period_returns(df)
        save_holding_period_returns(asset, returns)
        entry_years, hold_years, z, hover = matrix_from_returns(returns)
        symbol = str(pd.read_csv(_price_path(asset), nrows=1, encoding="utf-8-sig")["symbol"].iloc[0])
        asset_matrices[asset.key] = (asset, symbol, entry_years, hold_years, z, hover)
        ranges.append(
            f"{asset.name}: {df['date'].iloc[0]:%Y-%m-%d} ~ {df['date'].iloc[-1]:%Y-%m-%d}"
        )

    if not asset_matrices:
        raise RuntimeError("No asset data found.")

    fig = build_figure(asset_matrices)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(fig, ranges), encoding="utf-8")
    print(f"报告: {OUTPUT}")
    print(f"价格数据: {PRICE_DIR}")
    print(f"收益矩阵: {RETURN_DIR}")
    print(f"资产数: {len(asset_matrices)}")


if __name__ == "__main__":
    main()
