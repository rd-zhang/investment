#!/usr/bin/env python3
"""Download Fed funds target rate, Treasury yields (FRED) and SSE Composite (akshare)."""

from __future__ import annotations

from pathlib import Path

import akshare as ak
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "historical_data"

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
# DFEDTAR: single target rate 1982-09-27 → 2008-12-15; DFEDTARU: target range upper bound 2008-12-16 →
OLD_TARGET, NEW_TARGET_UPPER = "DFEDTAR", "DFEDTARU"


def _fred(series: str) -> pd.DataFrame:
    r = requests.get(FRED_CSV.format(series=series), timeout=60)
    r.raise_for_status()
    path = DATA_DIR / "_tmp_fred.csv"
    path.write_text(r.text, encoding="utf-8")
    df = pd.read_csv(path)
    path.unlink()
    df.columns = ["date", "rate"]
    df["date"] = pd.to_datetime(df["date"])
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    return df.dropna(subset=["rate"])


def download_fed_funds() -> Path:
    old, new = _fred(OLD_TARGET), _fred(NEW_TARGET_UPPER)
    old = old[old["date"] < new["date"].iloc[0]]
    df = pd.concat([old, new]).sort_values("date").reset_index(drop=True)

    out = pd.DataFrame(
        {"日期": df["date"].dt.strftime("%Y-%m-%d"), "利率": df["rate"].round(4)}
    )
    path = DATA_DIR / "fed_funds_target.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok fed_funds_target.csv rows={len(out)} {out['日期'].iloc[0]} → {out['日期'].iloc[-1]}")
    return path


def download_treasury() -> Path:
    ten, thirty = _fred("DGS10"), _fred("DGS30")
    df = pd.merge(
        ten.rename(columns={"rate": "y10"}),
        thirty.rename(columns={"rate": "y30"}),
        on="date",
        how="outer",
    ).sort_values("date")

    out = pd.DataFrame(
        {
            "日期": df["date"].dt.strftime("%Y-%m-%d"),
            "10年": df["y10"].round(2),
            "30年": df["y30"].round(2),
        }
    )
    path = DATA_DIR / "treasury_yields.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok treasury_yields.csv rows={len(out)} {out['日期'].iloc[0]} → {out['日期'].iloc[-1]}")
    return path


def download_sse() -> Path:
    df = ak.stock_zh_index_daily(symbol="sh000001")
    df["date"] = pd.to_datetime(df["date"])
    out = pd.DataFrame(
        {
            "日期": df["date"].dt.strftime("%Y-%m-%d"),
            "收盘": df["close"].round(2),
            "开盘": df["open"].round(2),
            "高": df["high"].round(2),
            "低": df["low"].round(2),
            "交易量": df["volume"],
        }
    )
    path = DATA_DIR / "sse_composite_full.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(
        f"ok sse_composite_full.csv rows={len(out)} {out['日期'].iloc[0]} → {out['日期'].iloc[-1]}"
    )
    return path


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_fed_funds()
    download_treasury()
    download_sse()
