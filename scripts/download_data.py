#!/usr/bin/env python3
"""Download A-share / ETF history via akshare (East Money) into historical_data/."""

from __future__ import annotations

import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "historical_data"

DOWNLOADS: list[tuple[str, str, str]] = [
    ("159915", "159915_10y.csv", "etf"),
    ("300750", "300750_10y.csv", "stock"),
    ("300059", "300059_10y.csv", "stock"),
    ("601899", "601899_10y.csv", "stock"),
    ("603605", "603605_10y.csv", "stock"),
    ("300498", "300498_10y.csv", "stock"),
    ("002594", "002594_10y.csv", "stock"),
    ("601088", "601088_10y.csv", "stock"),
    ("002714", "002714_10y.csv", "stock"),
    ("600938", "600938_10y.csv", "stock"),
    ("605499", "605499_10y.csv", "stock"),
]


def _save_df(df: pd.DataFrame, path: Path) -> None:
    out = pd.DataFrame(
        {
            "日期": pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d"),
            "收盘": df["收盘"],
            "开盘": df["开盘"],
            "高": df["最高"],
            "低": df["最低"],
            "交易量": df["成交量"],
            "涨跌幅": df["涨跌幅"],
        }
    )
    out = out[out["收盘"] > 0].reset_index(drop=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")


def fetch(symbol: str, kind: str, start: str = "20160101") -> pd.DataFrame:
    if kind == "etf":
        try:
            return ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date=start, adjust="qfq")
        except Exception:
            pass
    try:
        return ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start, adjust="qfq")
    except Exception:
        sym = f"sh{symbol}" if symbol.startswith("6") else f"sz{symbol}"
        s = ak.stock_zh_a_daily(symbol=sym, start_date=start, end_date="20261231", adjust="qfq")
        s = s.sort_values("date")
        s["涨跌幅"] = s["close"].pct_change() * 100
        return s.rename(
            columns={
                "date": "日期",
                "open": "开盘",
                "close": "收盘",
                "high": "最高",
                "low": "最低",
                "volume": "成交量",
            }
        ).iloc[1:]


def download_all(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for symbol, fname, kind in DOWNLOADS:
        path = DATA_DIR / fname
        if path.exists() and not force:
            print(f"skip {fname} (exists)")
            continue
        for attempt in range(3):
            try:
                time.sleep(1.5)
                df = fetch(symbol, kind)
                _save_df(df, path)
                print(f"ok {fname} rows={len(df)}")
                break
            except Exception as e:
                print(f"retry {symbol} ({attempt + 1}/3): {e}")
                time.sleep(3)
        else:
            print(f"FAIL {symbol}")


if __name__ == "__main__":
    download_all()
