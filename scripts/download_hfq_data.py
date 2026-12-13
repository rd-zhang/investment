#!/usr/bin/env python3
"""Download backward-adjusted (后复权 hfq) daily OHLCV into historical_data/hfq/."""

from __future__ import annotations

import time
from pathlib import Path

import akshare as ak
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "historical_data" / "hfq"
TENCENT_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"

# (code, name, kind)  kind in {"ashare", "etf", "hk"}
TARGETS: list[tuple[str, str, str]] = [
    # --- 个人自选池：A股 (15) ---
    ("601899", "紫金矿业", "ashare"),
    ("601088", "中国神华", "ashare"),
    ("600028", "中国石化", "ashare"),
    ("601857", "中国石油", "ashare"),
    ("002714", "牧原股份", "ashare"),
    ("000510", "新金路", "ashare"),
    ("600900", "长江电力", "ashare"),
    ("601985", "中国核电", "ashare"),
    ("600035", "楚天高速", "ashare"),
    ("601166", "兴业银行", "ashare"),
    ("000338", "潍柴动力", "ashare"),
    ("600066", "宇通客车", "ashare"),
    ("600809", "山西汾酒", "ashare"),
    ("600177", "雅戈尔", "ashare"),
    ("002832", "比音勒芬", "ashare"),
    # --- 个人自选池：A股/QDII/商品 ETF & LOF (11) ---
    ("159870", "化工ETF鹏华", "etf"),
    ("159865", "养殖ETF", "etf"),
    ("512890", "红利低波ETF", "etf"),
    ("513530", "港股通红利ETF", "etf"),
    ("510300", "沪深300ETF", "etf"),
    ("515800", "中证800ETF", "etf"),
    ("513300", "纳斯达克ETF华夏", "etf"),
    ("159509", "纳指科技ETF景顺", "etf"),
    ("159529", "标普消费ETF景顺", "etf"),
    ("518880", "黄金ETF", "etf"),
    ("159985", "豆粕ETF", "etf"),
    ("161226", "国投白银LOF", "etf"),
    # --- 个人自选池：港股 & 港股ETF (4) ---
    ("00388", "香港交易所", "hk"),
    ("03441", "南方东西精选", "hk"),
    ("09863", "零跑汽车", "hk"),
    ("09896", "名创优品", "hk"),
    # --- 原 strategy_modes 其余标的 (8) ---
    ("159915", "创业板ETF", "etf"),
    ("300750", "宁德时代", "ashare"),
    ("002594", "比亚迪", "ashare"),
    ("300059", "东方财富", "ashare"),
    ("300498", "温氏股份", "ashare"),
    ("600938", "中国海油", "ashare"),
    ("605499", "东鹏饮料", "ashare"),
    ("603605", "珀莱雅", "ashare"),
]


def _prefix(code: str) -> str:
    if code.startswith(("5", "6", "9")):
        return f"sh{code}"
    return f"sz{code}"


def _save_ohlcv(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "close", "high", "low", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0].reset_index(drop=True)
    df["pct"] = df["close"].pct_change() * 100.0
    out = pd.DataFrame(
        {
            "日期": df["date"].dt.strftime("%Y-%m-%d"),
            "收盘": df["close"].round(4),
            "开盘": df["open"].round(4),
            "高": df["high"].round(4),
            "低": df["low"].round(4),
            "交易量": df["volume"].fillna(0).round(2),
            "涨跌幅": df["pct"].round(4),
        }
    )
    out.to_csv(path, index=False, encoding="utf-8-sig")


def fetch_ashare_hfq(code: str, start: str = "20150101", end: str = "20261231") -> pd.DataFrame:
    df = ak.stock_zh_a_daily(symbol=_prefix(code), start_date=start, end_date=end, adjust="hfq")
    return df[["date", "open", "high", "low", "close", "volume"]]


def fetch_etf_hfq(code: str) -> pd.DataFrame:
    sym = _prefix(code)
    windows = [
        ("2015-01-01", "2016-12-31"),
        ("2017-01-01", "2018-12-31"),
        ("2019-01-01", "2020-12-31"),
        ("2021-01-01", "2022-12-31"),
        ("2023-01-01", "2024-12-31"),
        ("2025-01-01", "2026-12-31"),
    ]
    rows: list[list] = []
    for beg, end in windows:
        r = requests.get(
            TENCENT_URL,
            params={"param": f"{sym},day,{beg},{end},640,hfq"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
        )
        r.raise_for_status()
        payload = r.json().get("data", {})
        if not isinstance(payload, dict) or sym not in payload:
            continue
        item = payload[sym]
        bars = item.get("hfqday") or item.get("day") or []
        for b in bars:
            rows.append(b[:6])
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    return df[["date", "open", "high", "low", "close", "volume"]]


def fetch_hk_hfq(code: str) -> pd.DataFrame:
    df = ak.stock_hk_daily(symbol=code, adjust="hfq")
    return df[["date", "open", "high", "low", "close", "volume"]]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, str, str]] = []
    for code, name, kind in TARGETS:
        fname = f"{code}_hk_hfq.csv" if kind == "hk" else f"{code}_hfq.csv"
        path = OUT_DIR / fname
        ok = False
        last_err = ""
        for attempt in range(3):
            try:
                if kind == "ashare":
                    df = fetch_ashare_hfq(code)
                elif kind == "etf":
                    df = fetch_etf_hfq(code)
                else:
                    df = fetch_hk_hfq(code)
                if df.empty:
                    raise ValueError("empty dataframe")
                _save_ohlcv(df, path)
                saved = pd.read_csv(path, encoding="utf-8-sig")
                print(f"OK  {fname:18s} {name:10s} rows={len(saved):4d} {saved['日期'].iloc[0]} -> {saved['日期'].iloc[-1]}")
                ok = True
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(1.5 * (attempt + 1))
        if not ok:
            print(f"ERR {fname:18s} {name:10s} {last_err[:120]}")
            failures.append((code, name, last_err))
        time.sleep(0.3)

    print(f"\nDone: {len(TARGETS) - len(failures)}/{len(TARGETS)} succeeded.")
    if failures:
        print("Failures:", failures)


if __name__ == "__main__":
    main()
