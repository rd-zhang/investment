#!/usr/bin/env python3
"""Daily 14:00 BJT quantitative signal scanner & PushPlus notifier."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "historical_data"
HFQ_DIR = DATA_DIR / "hfq"
STATE_FILE = DATA_DIR / ".monitor_state.json"

PUSHPLUS_URL = "https://www.pushplus.plus/send"
TENCENT_QT_URL = "https://qt.gtimg.cn/q="
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
BJT = timezone(timedelta(hours=8))

# (code, name, kind, bucket)
WATCHLIST: list[tuple[str, str, str, str]] = [
    ("512890", "红利低波ETF", "etf", "core"),
    ("600900", "长江电力", "ashare", "core"),
    ("513530", "港股通红利ETF", "etf", "core"),
    ("03441", "南方东西精选", "hk", "core"),
    ("513300", "纳斯达克ETF华夏", "etf", "core"),
    ("159915", "创业板ETF", "etf", "core"),
    ("601088", "中国神华", "ashare", "core"),
    ("518880", "黄金ETF", "etf", "core"),
    ("159985", "豆粕ETF", "etf", "core"),
    ("600809", "山西汾酒", "ashare", "growth_swing"),
    ("002832", "比音勒芬", "ashare", "growth_swing"),
    ("00388", "香港交易所", "hk", "growth_swing"),
    ("600066", "宇通客车", "ashare", "growth_swing"),
    ("600177", "雅戈尔", "ashare", "growth_swing"),
    ("159529", "标普消费ETF景顺", "etf", "growth_swing"),
    ("510300", "沪深300ETF", "etf", "value_band"),
    ("515800", "中证800ETF", "etf", "value_band"),
    ("601985", "中国核电", "ashare", "value_band"),
    ("601166", "兴业银行", "ashare", "value_band"),
    ("600035", "楚天高速", "ashare", "value_band"),
    ("09863", "零跑汽车", "hk", "golden_pit"),
    ("09896", "名创优品", "hk", "golden_pit"),
    ("161226", "国投白银LOF", "etf", "golden_pit"),
    ("002714", "牧原股份", "ashare", "cycle"),
    ("159865", "养殖ETF", "etf", "cycle"),
    ("159870", "化工ETF鹏华", "etf", "cycle"),
    ("000510", "新金路", "ashare", "cycle"),
    ("601899", "紫金矿业", "ashare", "cycle"),
    ("000338", "潍柴动力", "ashare", "cycle"),
    ("601857", "中国石油", "ashare", "cycle"),
    ("600028", "中国石化", "ashare", "cycle"),
]


def _qt_symbol(code: str, kind: str) -> str:
    if kind == "hk":
        return f"hk{code}"
    if code.startswith(("5", "6", "9")):
        return f"sh{code}"
    return f"sz{code}"


def fetch_tencent_quotes(symbols: list[str]) -> dict[str, dict]:
    """Fetch batch intraday quotes from Tencent gtimg."""
    out: dict[str, dict] = {}
    for i in range(0, len(symbols), 25):
        chunk = symbols[i : i + 25]
        r = requests.get(TENCENT_QT_URL + ",".join(chunk), timeout=15)
        r.raise_for_status()
        for line in r.text.strip().splitlines():
            if "=\"" not in line:
                continue
            key_part, val_part = line.split("=\"", 1)
            sym = key_part.split("_")[-1].strip()
            fields = val_part.rstrip("\";").split("~")
            if len(fields) < 33:
                continue
            try:
                price = float(fields[3])
                prev_close = float(fields[4]) if fields[4] else price
                pct = float(fields[32]) if fields[32] else ((price / prev_close - 1.0) * 100.0 if prev_close > 0 else 0.0)
                raw_ts = fields[30].strip()
                if "/" in raw_ts:
                    quote_date = raw_ts.split(" ")[0].replace("/", "-")
                else:
                    quote_date = f"{raw_ts[:4]}-{raw_ts[4:6]}-{raw_ts[6:8]}" if len(raw_ts) >= 8 else ""
                out[sym] = {"price": price, "prev_close": prev_close, "pct": pct, "date": quote_date}
            except ValueError:
                continue
    return out


def fetch_latest_vix() -> tuple[float, str]:
    try:
        r = requests.get(CBOE_VIX_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
        last = lines[-1].split(",")
        dt = pd.to_datetime(last[0], format="%m/%d/%Y").strftime("%Y-%m-%d")
        return float(last[4]), dt
    except Exception:
        df = pd.read_csv(DATA_DIR / "vix_full.csv", encoding="utf-8-sig")
        return float(df["收盘"].iloc[-1]), str(df["日期"].iloc[-1])


def fetch_index_pe_stats(lg_name: str) -> dict | None:
    """Fetch latest PE-TTM and 10-year (~2430 trading days) percentile via akshare (optional)."""
    try:
        import akshare as ak  # type: ignore

        pe = ak.stock_index_pe_lg(symbol=lg_name)
        pe_col = "滚动市盈率" if "滚动市盈率" in pe.columns else pe.columns[2]
        vals = pd.to_numeric(pe[pe_col], errors="coerce").dropna()
        if len(vals) < 60:
            return None
        win = vals.tail(2430)
        cur = float(vals.iloc[-1])
        pct10 = float((win <= cur).mean() * 100.0)
        return {"pe": round(cur, 2), "pct10": round(pct10, 1)}
    except Exception:
        return None


def fetch_tencent_hfq_fallback(code: str, kind: str) -> pd.Series:
    """Fetch recent ~3-5 years of daily closes from Tencent fqkline when local hfq CSV is missing."""
    sym = _qt_symbol(code, kind)
    rows: list[list] = []
    for beg, end in [("2021-01-01", "2023-12-31"), ("2024-01-01", "2026-12-31")]:
        r = requests.get(
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
            params={"param": f"{sym},day,{beg},{end},640,hfq"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        r.raise_for_status()
        item = r.json().get("data", {}).get(sym, {})
        bars = item.get("hfqday") or item.get("day") or []
        rows.extend(b[:6] for b in bars)
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].astype(float).sort_index().drop_duplicates()


def fetch_csi800_monthly_ma50() -> tuple[float, float] | None:
    """Fetch CSI 800 (sh000906) monthly closes and compute monthly MA50."""
    try:
        r = requests.get(
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
            params={"param": "sh000906,month,,,60"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        r.raise_for_status()
        bars = r.json().get("data", {}).get("sh000906", {}).get("month", [])
        closes = [float(b[2]) for b in bars if len(b) >= 3]
        if len(closes) < 50:
            return None
        return round(closes[-1], 2), round(float(np.mean(closes[-50:])), 2)
    except Exception:
        return None


def load_hfq_series(code: str, kind: str) -> pd.Series:
    fname = f"{code}_hk_hfq.csv" if kind == "hk" else f"{code}_hfq.csv"
    path = HFQ_DIR / fname
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["日期"])
        return df.set_index("date")["收盘"].astype(float).sort_index()
    return fetch_tencent_hfq_fallback(code, kind)


def with_today_est(s: pd.Series, quote: dict | None, today_str: str) -> tuple[pd.Series, float]:
    """Append estimated hfq close for today using intraday pct_change if quote is for today."""
    if quote and quote.get("date") == today_str and quote["price"] > 0:
        today_dt = pd.Timestamp(today_str)
        if today_dt > s.index[-1]:
            est_close = float(s.iloc[-1]) * (1.0 + quote["pct"] / 100.0)
            s = pd.concat([s, pd.Series([est_close], index=[today_dt])])
        return s, float(quote["pct"])
    return s, float(s.pct_change().iloc[-1] * 100.0) if len(s) > 1 else 0.0


def evaluate_signals(today_str: str, force: bool = False) -> tuple[bool, list[dict], dict]:
    qt_syms = [_qt_symbol(c, k) for c, _, k, _ in WATCHLIST] + ["sz399006", "sh000922"]
    quotes = fetch_tencent_quotes(qt_syms)

    # Holiday check: if neither CSI300 ETF nor 600900 has today's quote date, market is closed
    sample_dates = {quotes[s]["date"] for s in ("sh510300", "sh600900") if s in quotes}
    is_trading_day = today_str in sample_dates
    if not is_trading_day and not force:
        return False, [], {"reason": f"非交易日或尚未开盘 (行情日期: {sorted(sample_dates)})"}

    vix_val, vix_date = fetch_latest_vix()
    cyb_q = quotes.get("sz399006")
    div_q = quotes.get("sh000922")
    if cyb_q and div_q and div_q["price"] > 0:
        cyb_div_ratio = cyb_q["price"] / div_q["price"]
    else:
        cyb_df = pd.read_csv(DATA_DIR / "chinext_full.csv", encoding="utf-8-sig")
        div_df = pd.read_csv(DATA_DIR / "csi_dividend_full.csv", encoding="utf-8-sig")
        cyb_div_ratio = float(cyb_df["收盘"].iloc[-1]) / float(div_df["收盘"].iloc[-1])

    pe300 = fetch_index_pe_stats("沪深300")
    pe800 = fetch_index_pe_stats("中证800")
    csi800_m = fetch_csi800_monthly_ma50()

    signals: list[dict] = []

    # S14: CSI 300 10Y PE 28 Rule
    if pe300:
        if pe300["pct10"] <= 20.0:
            signals.append({"name": "沪深300ETF(510300)", "bucket": "3·28估值轮动(S14)", "action": "BUY_FULL", "label": "28法买入", "reason": f"沪深300 PE={pe300['pe']} (10年分位 {pe300['pct10']}% ≤ 20%)"})
        elif pe300["pct10"] <= 25.0:
            signals.append({"name": "沪深300ETF(510300)", "bucket": "3·28估值轮动(S14)", "action": "WATCH", "label": "低估预警", "reason": f"沪深300 10年PE分位 {pe300['pct10']}% 逼近 20% 买线"})
        elif pe300["pct10"] >= 80.0:
            signals.append({"name": "沪深300ETF(510300)", "bucket": "3·28估值轮动(S14)", "action": "SELL_ALL", "label": "28法清仓", "reason": f"沪深300 PE={pe300['pe']} (10年分位 {pe300['pct10']}% ≥ 80%)"})
        elif pe300["pct10"] >= 75.0:
            signals.append({"name": "沪深300ETF(510300)", "bucket": "3·28估值轮动(S14)", "action": "WATCH", "label": "高估警戒", "reason": f"沪深300 10年PE分位 {pe300['pct10']}% ≥ 75%，关注MA20滞涨"})

    # S15: CSI 800 Monthly MA50 + PE
    if csi800_m or pe800:
        below_ma50 = bool(csi800_m and csi800_m[0] < csi800_m[1])
        pe800_val = pe800["pe"] if pe800 else None
        pe800_pct = pe800["pct10"] if pe800 else None
        if (pe800_val is not None and pe800_val < 12.0) or (pe800_pct is not None and pe800_pct <= 20.0):
            signals.append({"name": "中证800ETF(515800)", "bucket": "3·中证800估值(S15)", "action": "BUY_FULL", "label": "重仓布局", "reason": f"中证800 PE={pe800_val}(分位{pe800_pct}%), 月线MA50={csi800_m[1] if csi800_m else 'N/A'}"})
        elif below_ma50 and (pe800_pct is None or pe800_pct <= 35.0):
            signals.append({"name": "中证800ETF(515800)", "bucket": "3·中证800估值(S15)", "action": "BUY", "label": "破MA50分批建底仓", "reason": f"中证800={csi800_m[0]} < 月线MA50({csi800_m[1]}), PE={pe800_val}(分位{pe800_pct}%)"})
        elif (pe800_val is not None and pe800_val >= 18.0) or (pe800_pct is not None and pe800_pct >= 75.0):
            signals.append({"name": "中证800ETF(515800)", "bucket": "3·中证800估值(S15)", "action": "TRIM", "label": "高估滞涨止盈预警", "reason": f"中证800 PE={pe800_val}(分位{pe800_pct}%)"})

    # Special S12 rule for 159915
    if cyb_div_ratio < 0.35:
        signals.append({"name": "创业板ETF(159915)", "bucket": "1·核心轮动(S12)", "action": "BUY_FULL", "label": "强买(补满)", "reason": f"创业板/红利比值={cyb_div_ratio:.4f} < 0.35"})
    elif cyb_div_ratio < 0.40:
        signals.append({"name": "创业板ETF(159915)", "bucket": "1·核心轮动(S12)", "action": "BUY", "label": "买入半仓", "reason": f"创业板/红利比值={cyb_div_ratio:.4f} < 0.40"})
    elif cyb_div_ratio < 0.42:
        signals.append({"name": "创业板ETF(159915)", "bucket": "1·核心轮动(S12)", "action": "WATCH", "label": "临界预警", "reason": f"创业板/红利比值={cyb_div_ratio:.4f} 逼近 0.40 买线"})
    elif cyb_div_ratio > 0.65:
        signals.append({"name": "创业板ETF(159915)", "bucket": "1·核心轮动(S12)", "action": "SELL_ALL", "label": "清仓切红利", "reason": f"创业板/红利比值={cyb_div_ratio:.4f} > 0.65"})
    elif cyb_div_ratio > 0.60:
        signals.append({"name": "创业板ETF(159915)", "bucket": "1·核心轮动(S12)", "action": "TRIM", "label": "减半止盈", "reason": f"创业板/红利比值={cyb_div_ratio:.4f} > 0.60(加息期早兑现)"})

    for code, name, kind, bucket in WATCHLIST:
        sym = _qt_symbol(code, kind)
        q = quotes.get(sym)
        s, pct_today = with_today_est(load_hfq_series(code, kind), q, today_str)
        spot = q["price"] if q else float(s.iloc[-1])

        dd120 = (s.iloc[-1] / s.tail(120).max() - 1.0) * 100.0
        dd180 = (s.iloc[-1] / s.tail(180).max() - 1.0) * 100.0
        dd360 = (s.iloc[-1] / s.tail(360).max() - 1.0) * 100.0
        ma60 = s.tail(60).mean()
        ma120 = s.tail(120).mean()
        ma200 = s.tail(200).mean()
        ma250 = s.tail(250).mean()
        bias200 = (s.iloc[-1] / ma200 - 1.0) * 100.0
        bias250 = (s.iloc[-1] / ma250 - 1.0) * 100.0
        bb_mid = s.rolling(20).mean().iloc[-1]
        bb_std = s.rolling(20).std().iloc[-1]
        pct_b = ((s.iloc[-1] - (bb_mid - 2 * bb_std)) / (4 * bb_std) * 100.0) if bb_std > 0 else 50.0
        low250 = s.tail(250).min()
        rec250 = (s.iloc[-1] / low250 - 1.0) * 100.0

        if bucket == "core":
            if code == "513300":
                if vix_val >= 35.0:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "BUY_FULL", "label": "极端恐慌买", "reason": f"VIX={vix_val:.2f} ≥ 35, 现价{spot:.3f} ({pct_today:+.2f}%)"})
                elif vix_val >= 27.0 and pct_today <= -1.5:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "BUY", "label": "恐慌战术买", "reason": f"VIX={vix_val:.2f}≥27 且日跌{pct_today:.2f}%"})
                elif vix_val <= 22.0 and bias250 >= 18.0:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "TRIM", "label": "战术止盈", "reason": f"VIX={vix_val:.2f}≤22 且偏离年线{bias250:+.1f}%"})
            elif code != "159915":
                if dd120 <= -18.0:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "BUY", "label": "深跌加仓", "reason": f"120日回撤{dd120:.1f}% ≤ -18%, 现价{spot:.3f}"})
                elif dd120 <= -12.0:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "BUY", "label": "1档加仓", "reason": f"120日回撤{dd120:.1f}% ≤ -12%, 现价{spot:.3f}"})
                elif bias250 >= 15.0:
                    signals.append({"name": f"{name}({code})", "bucket": "1·核心底仓", "action": "TRIM", "label": "高估减仓15%", "reason": f"偏离MA250 {bias250:+.1f}% ≥ +15%, 现价{spot:.3f}"})

        elif bucket == "growth_swing":
            if dd180 <= -35.0:
                signals.append({"name": f"{name}({code})", "bucket": "2·成长高抛低吸", "action": "BUY_FULL", "label": "3档重仓买", "reason": f"180日回撤{dd180:.1f}% ≤ -35%, 现价{spot:.2f}"})
            elif dd180 <= -25.0:
                signals.append({"name": f"{name}({code})", "bucket": "2·成长高抛低吸", "action": "BUY", "label": "2档加仓", "reason": f"180日回撤{dd180:.1f}% ≤ -25%, 现价{spot:.2f}"})
            elif dd180 <= -18.0:
                signals.append({"name": f"{name}({code})", "bucket": "2·成长高抛低吸", "action": "BUY", "label": "1档试探买(加息期)", "reason": f"180日回撤{dd180:.1f}% ≤ -18%, 现价{spot:.2f}"})
            elif bias200 >= 20.0:
                signals.append({"name": f"{name}({code})", "bucket": "2·成长高抛低吸", "action": "TRIM", "label": "减至30~40%底仓", "reason": f"偏离MA200 {bias200:+.1f}% ≥ +20%, 现价{spot:.2f}"})

        elif bucket == "value_band":
            if dd120 <= -12.0 and pct_b < 10.0:
                signals.append({"name": f"{name}({code})", "bucket": "3·估值波段", "action": "BUY", "label": "下轨波段买", "reason": f"120日回撤{dd120:.1f}% 且 BB %B={pct_b:.0f}% < 10%"})
            elif pct_b > 90.0:
                signals.append({"name": f"{name}({code})", "bucket": "3·估值波段", "action": "SELL", "label": "上轨波段卖", "reason": f"BB %B={pct_b:.0f}% > 90%, 现价{spot:.2f}"})

        elif bucket == "golden_pit":
            if dd360 <= -45.0 and pct_b < 10.0:
                signals.append({"name": f"{name}({code})", "bucket": "4·高波黄金坑", "action": "BUY", "label": "黄金坑短线触发", "reason": f"360日回撤{dd360:.1f}% ≤ -45% 且 BB %B={pct_b:.0f}% (确认缩量/低溢价)"})
            elif s.iloc[-1] >= ma60 and rec250 >= 20.0:
                signals.append({"name": f"{name}({code})", "bucket": "4·高波黄金坑", "action": "SELL", "label": "快进快出止盈检查", "reason": f"已站上MA60且自低点反弹{rec250:.1f}%"})

        elif bucket == "cycle":
            if dd360 <= -55.0:
                signals.append({"name": f"{name}({code})", "bucket": "5·强周期大波段", "action": "BUY_FULL", "label": "3档周期底买", "reason": f"360日回撤{dd360:.1f}% ≤ -55%, 现价{spot:.2f}"})
            elif dd360 <= -45.0:
                signals.append({"name": f"{name}({code})", "bucket": "5·强周期大波段", "action": "BUY", "label": "2档周期买", "reason": f"360日回撤{dd360:.1f}% ≤ -45%, 现价{spot:.2f}"})
            elif dd360 <= -35.0:
                signals.append({"name": f"{name}({code})", "bucket": "5·强周期大波段", "action": "BUY", "label": "1档周期试探", "reason": f"360日回撤{dd360:.1f}% ≤ -35%, 现价{spot:.2f}"})
            elif s.iloc[-1] > ma120 and rec250 >= 45.0:
                signals.append({"name": f"{name}({code})", "bucket": "5·强周期大波段", "action": "SELL", "label": "周期止盈检查", "reason": f"站上MA120且自低点反弹{rec250:.1f}% ≥ 45%"})

    meta = {
        "date": today_str,
        "vix": round(vix_val, 2),
        "vix_date": vix_date,
        "cyb_div_ratio": round(cyb_div_ratio, 4),
        "pe300": pe300,
        "pe800": pe800,
        "csi800_m": csi800_m,
    }
    return True, signals, meta


def _load_prev_state() -> dict[str, str]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state(state: dict[str, str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def send_pushplus(token: str, title: str, content: str, topic: str = "") -> None:
    payload: dict = {"token": token, "title": title, "content": content, "template": "markdown"}
    if topic:
        payload["topic"] = topic
    r = requests.post(PUSHPLUS_URL, json=payload, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != 200:
        raise RuntimeError(f"PushPlus error: {data}")
    print("PushPlus sent:", data)


def send_wechat(webhook_url: str, title: str, content: str) -> None:
    """Send Markdown message via WeCom (企业微信) group bot webhook (4096-byte limit)."""
    full = f"## {title}\n{content}"
    encoded = full.encode("utf-8")
    if len(encoded) > 3950:
        full = encoded[:3950].decode("utf-8", errors="ignore") + "\n\n*(内容过长已截断)*"
    r = requests.post(webhook_url, json={"msgtype": "markdown", "markdown": {"content": full}}, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("errcode") != 0:
        raise RuntimeError(f"WeChat webhook error: {data}")
    print("WeChat webhook sent:", data)


def send_feishu(webhook_url: str, title: str, content: str) -> None:
    """Send interactive Markdown card via Feishu (飞书) custom bot webhook."""
    payload = {
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": title}, "template": "blue"},
            "elements": [{"tag": "markdown", "content": content}],
        },
    }
    r = requests.post(webhook_url, json=payload, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("code", 0) != 0 and data.get("StatusCode", 0) != 0:
        raise RuntimeError(f"Feishu webhook error: {data}")
    print("Feishu webhook sent:", data)


def format_markdown(signals: list[dict], new_keys: set[str], meta: dict) -> tuple[str, str]:
    buys = [s for s in signals if s["action"].startswith("BUY")]
    sells = [s for s in signals if s["action"] in ("SELL", "SELL_ALL", "TRIM")]
    watches = [s for s in signals if s["action"] == "WATCH"]

    title = f"📊 {meta['date']} 量化信号: 买{len(buys)} / 卖{len(sells)} / 预警{len(watches)}"
    pe300_str = f"{meta['pe300']['pe']}({meta['pe300']['pct10']}%)" if meta.get("pe300") else "N/A"
    pe800_str = f"{meta['pe800']['pe']}({meta['pe800']['pct10']}%)" if meta.get("pe800") else "N/A"
    ma50_str = f"{meta['csi800_m'][0]}/{meta['csi800_m'][1]}" if meta.get("csi800_m") else "N/A"
    lines = [
        f"### {meta['date']} 量化信号扫描",
        f"- **VIX**: `{meta['vix']}` ({meta['vix_date']}) | **创业板/红利比值**: `{meta['cyb_div_ratio']}` | **美元周期**: 加息期",
        f"- **沪深300 PE(10Y分位)**: `{pe300_str}` | **中证800 PE(分位)**: `{pe800_str}` | **中证800/MA50**: `{ma50_str}`",
        "",
    ]
    for sec_title, items in [("🟢 买入 / 加仓信号", buys), ("🔴 卖出 / 止盈信号", sells), ("🟡 临界预警", watches)]:
        if not items:
            continue
        lines.append(f"#### {sec_title}")
        for it in items:
            tag = "🆕 " if f"{it['name']}|{it['action']}" in new_keys else ""
            lines.append(f"- {tag}**{it['name']}** [{it['bucket']}] → **{it['label']}**（{it['reason']}）")
        lines.append("")

    if not signals:
        lines.append("今日 30 只自选标的均未触发买卖或预警阈值，继续持仓/待机。")
    return title, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print message without sending PushPlus")
    parser.add_argument("--force", action="store_true", help="Run even on non-trading days")
    parser.add_argument("--always-notify", action="store_true", help="Send PushPlus even if no new signal")
    args = parser.parse_args()

    today_str = datetime.now(BJT).strftime("%Y-%m-%d")
    ok, signals, meta = evaluate_signals(today_str, force=args.force)
    if not ok:
        print(f"Skip: {meta['reason']}")
        return

    prev_state = _load_prev_state()
    cur_state = {s["name"]: s["action"] for s in signals}
    new_keys = {f"{s['name']}|{s['action']}" for s in signals if prev_state.get(s["name"]) != s["action"]}

    title, md = format_markdown(signals, new_keys, meta)
    print(title)
    print(md)

    always = args.always_notify or os.getenv("ALWAYS_NOTIFY", "").lower() == "true"
    should_send = bool(new_keys) or always

    if args.dry_run:
        print("\n[dry-run] Skip PushPlus & state update.")
        return

    if not should_send:
        print("\nNo new signal changes today; skip PushPlus.")
        _save_state(cur_state)
        return

    token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    topic = os.getenv("PUSHPLUS_TOPIC", "").strip()
    wechat_url = os.getenv("WECHAT_WEBHOOK_URL", "").strip()
    feishu_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if not token and not wechat_url and not feishu_url:
        raise SystemExit("Missing PUSHPLUS_TOKEN, WECHAT_WEBHOOK_URL, and FEISHU_WEBHOOK_URL.")
    if token:
        send_pushplus(token, title, md, topic=topic)
    if wechat_url:
        send_wechat(wechat_url, title, md)
    if feishu_url:
        send_feishu(feishu_url, title, md)
    _save_state(cur_state)


if __name__ == "__main__":
    main()
