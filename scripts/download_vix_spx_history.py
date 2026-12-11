#!/usr/bin/env python3
"""Download full-history VIX / S&P 500 daily closes from CBOE into historical_data/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "historical_data"

VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
SPX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


def _fetch(url: str) -> pd.DataFrame:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    path = DATA_DIR / "_tmp_cboe.csv"
    path.write_text(r.text, encoding="utf-8")
    df = pd.read_csv(path)
    path.unlink()
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    return df.sort_values("DATE").reset_index(drop=True)


def download_vix() -> Path:
    df = _fetch(VIX_URL)
    out = pd.DataFrame(
        {
            "日期": df["DATE"].dt.strftime("%Y-%m-%d"),
            "收盘": df["CLOSE"].round(2),
            "开盘": df["OPEN"].round(2),
            "高": df["HIGH"].round(2),
            "低": df["LOW"].round(2),
        }
    )
    path = DATA_DIR / "vix_full.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok vix_full.csv rows={len(out)} {out['日期'].iloc[0]} → {out['日期'].iloc[-1]}")
    return path


def download_spx() -> Path:
    df = _fetch(SPX_URL)
    out = pd.DataFrame(
        {
            "日期": df["DATE"].dt.strftime("%Y-%m-%d"),
            "收盘": df["SPX"].round(2),
        }
    )
    path = DATA_DIR / "sp500_full.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"ok sp500_full.csv rows={len(out)} {out['日期'].iloc[0]} → {out['日期'].iloc[-1]}")
    return path


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_vix()
    download_spx()
