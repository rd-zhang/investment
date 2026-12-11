#!/usr/bin/env python3
"""Download full-history CSI 300, SSE Composite, ChiNext, CSI Dividend (price & TR), and China Treasury data."""

from __future__ import annotations

from pathlib import Path

import akshare as ak
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "historical_data"
CSINDEX_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"


def _save_ohlcv(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["pct"] = df["close"].astype(float).pct_change() * 100.0
    out = pd.DataFrame(
        {
            "日期": df["date"].dt.strftime("%Y-%m-%d"),
            "收盘": df["close"].astype(float).round(4),
            "开盘": df["open"].astype(float).round(4),
            "高": df["high"].astype(float).round(4),
            "低": df["low"].astype(float).round(4),
            "交易量": df["volume"] if "volume" in df.columns else 0,
            "涨跌幅": df["pct"].round(4),
        }
    )
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok {path.name} rows={len(out)} {out['日期'].iloc[0]} -> {out['日期'].iloc[-1]}")


def download_sina_index(symbol: str, fname: str) -> None:
    df = ak.stock_zh_index_daily(symbol=symbol)
    _save_ohlcv(df, DATA_DIR / fname)


def download_sina_etf(symbol: str, fname: str) -> None:
    df = ak.fund_etf_hist_sina(symbol=symbol)
    _save_ohlcv(df, DATA_DIR / fname)


def download_csindex(code: str, fname: str, start: str = "20080101", end: str = "20261231") -> None:
    r = requests.get(
        CSINDEX_URL,
        params={"indexCode": code, "startDate": start, "endDate": end},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    r.raise_for_status()
    rows = r.json()["data"]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["tradeDate"], format="%Y%m%d")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    close = pd.to_numeric(df["close"], errors="coerce")
    df["close"] = close
    df["open"] = pd.to_numeric(df["open"], errors="coerce").fillna(close)
    df["high"] = pd.to_numeric(df["high"], errors="coerce").fillna(close)
    df["low"] = pd.to_numeric(df["low"], errors="coerce").fillna(close)
    df["volume"] = pd.to_numeric(df["tradingVol"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    _save_ohlcv(df, DATA_DIR / fname)


def download_china_bond_yields(fname: str = "china_treasury_yields.csv") -> None:
    df = ak.bond_zh_us_rate(start_date="20020101")
    df["date"] = pd.to_datetime(df["日期"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out = pd.DataFrame(
        {
            "日期": df["date"].dt.strftime("%Y-%m-%d"),
            "2年": pd.to_numeric(df["中国国债收益率2年"], errors="coerce"),
            "5年": pd.to_numeric(df["中国国债收益率5年"], errors="coerce"),
            "10年": pd.to_numeric(df["中国国债收益率10年"], errors="coerce"),
            "30年": pd.to_numeric(df["中国国债收益率30年"], errors="coerce"),
        }
    ).dropna(subset=["10年"])
    path = DATA_DIR / fname
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok {path.name} rows={len(out)} {out['日期'].iloc[0]} -> {out['日期'].iloc[-1]}")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_sina_index("sh000300", "csi300_full.csv")
    download_sina_index("sh000001", "sse_composite_full.csv")
    download_sina_index("sz399006", "chinext_full.csv")
    download_csindex("000922", "csi_dividend_full.csv")
    download_csindex("H00922", "csi_dividend_tr_full.csv")
    download_sina_index("sh000012", "china_treasury_index_full.csv")
    download_sina_etf("sh511010", "china_treasury_etf_full.csv")
    download_china_bond_yields()
