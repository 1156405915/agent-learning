#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A 股 / ETF 持仓日内做 T（v2.0 自适应近端分位振幅 + 今开/VWAP 动态重锚 + 右侧拐点 + 本地新闻催化联动）。

v2.0 核心升级（针对实盘“区间太宽摸不到”与“单边市左侧接飞刀”痛点重构）：
  1. 【剔除隔夜缺口 + 近端衰减中位波幅】：
     废除被两周前暴涨暴跌拉虚高的 14 日简单均值 ATR 与易失真的传统 CDP，
     改取近 5 日(70%权重)与近 12 日(30%权重)的【纯日内真实半振幅中位数】，波动收敛时网格同步收紧，贴合当下真实股性。
  2. 【盘前昨收预估 + 09:25 今开 / 盘中 VWAP 动态重锚定】：
     高开或低开后自动将做 T 中轴平移至当日真实交战区（0.80*今开 + 0.20*昨收，盘中融合实时分时黄线 VWAP），杜绝高开秒卖飞、低开上轨悬空摸不到。
  3. 【ETF / 转债 0.001 元三位小数高精度与低摩擦适配】：
     自动识别 51/56/58/159 开头 ETF，全程保留 3 位小数并匹配免印花税低保底阈值，解决低价 ETF 两位小数四舍五入后一二档重叠、跨度超过 3% 的问题。
  4. 【趋势非对称倾斜 + 本地 SQLite 新闻/研报库多空联动】：
     均线下弱势或命中近期利空时自动拉近高抛位（主做反抽倒 T 降本）、压深低吸位；多头或命中 S/A 级利好时上移高抛位防卖飞、拉近回踩低吸位。
  5. 【触线预备 + 右侧 1 分钟拐头确认 + 单笔硬止损】：
     脉冲连拉不急卖、滞涨拐头再高抛；急杀瀑布不盲接、止跌回升再低吸，并设单笔反向破位硬止损锁死最大回撤。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
import sys
import time
import akshare as ak
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def to_full_symbol(code: str) -> str:
    """将 6 位证券代码转换为腾讯接口所需的 sh/sz/bj 前缀格式。"""
    c = code.strip().lower()
    if c.startswith(("sh", "sz", "bj")):
        return c
    c = c.zfill(6)
    if c.startswith(("6", "5", "9", "11")):
        return f"sh{c}"
    if c.startswith(("4", "8")):
        return f"bj{c}"
    return f"sz{c}"


def is_etf_or_bond_symbol(full_symbol: str) -> bool:
    """判断是否为免征印花税的场内 ETF 或可转债。"""
    return full_symbol.startswith(("sh51", "sh52", "sh56", "sh58", "sz15", "sz16", "sh11", "sz12"))


def get_price_decimals(full_symbol: str) -> int:
    """返回证券最小报价小数位数：场内 ETF 为 3 位小数（0.001 元），A 股与多数转债为 2 位小数（0.01 元）。"""
    if full_symbol.startswith(("sh51", "sh52", "sh56", "sh58", "sz15", "sz16")):
        return 3
    return 2


def fmt_px(price: float, decimals: int = 2) -> str:
    """按证券品种对应的最小报价精度格式化价格字符串。"""
    return f"{price:.{decimals}f}"


def fetch_realtime_quote_and_vwap(full_symbol: str) -> dict:
    """
    拉取腾讯实时盘口并精确计算当前分时黄线均价（VWAP = 当日累计成交总额 / 当日累计成交总股数）。
    通过判断 VWAP 是否落在当日 [最低价, 最高价] 区间自动校准股票(100股/手)、转债(10张/手)与 ETF 单位系数。
    """
    resp = requests.get(f"http://qt.gtimg.cn/q={full_symbol}", timeout=8)
    resp.encoding = "gbk"
    if "~" not in resp.text:
        raise ValueError(f"未查询到证券代码: {full_symbol}")

    p = resp.text.split("~")
    if len(p) < 40 or not p[3]:
        raise ValueError(f"证券 {full_symbol} 返回盘口数据不完整")

    price = float(p[3] or 0)
    prev_close = float(p[4] or 0)
    open_px = float(p[5] or 0)
    high_px = float(p[33] or 0)
    low_px = float(p[34] or 0)
    vol_lots = float(p[36] or 0)
    amt_wan = float(p[37] or 0)
    pct = float(p[32] or 0)

    vwap = price
    if vol_lots > 0 and amt_wan > 0 and low_px > 0 and high_px > 0:
        total_yuan = amt_wan * 10000.0
        for mult in (100.0, 10.0, 1.0):
            cand = total_yuan / (vol_lots * mult)
            if low_px * 0.98 <= cand <= high_px * 1.02:
                vwap = cand
                break

    return {
        "name": p[1],
        "code": p[2],
        "full_symbol": full_symbol,
        "price": price,
        "prev_close": prev_close,
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "pct": pct,
        "vwap": vwap,
        "amount_yi": amt_wan / 10000.0,
        "turnover_pct": float(p[38] or 0) if p[38] not in ("", "-") else 0.0,
    }


def scan_local_news_catalyst(
    code: str,
    name: str,
    ref_dt_str: str | None = None,
    db_path: Path | None = None,
) -> dict:
    """
    从本地 SQLite 7×24 快讯库与深度研报库扫描目标个股/ETF 主题近 36 小时内的多空催化信号，实现“新闻情绪 -> 做T网格倾斜”联动。

    边界与防未来函数：
      传入 `ref_dt_str`（如历史回放日 '2026-12-29'）时，仅检索 `<= ref_dt_str 09:25:00` 之前已发布的快讯与研报，严格杜绝回测穿越。
    """
    target_db = db_path or (PROJECT_ROOT / "data" / "news.db")
    default_res = {"sentiment": "NEUTRAL", "score": 0, "summary": "近36h无直接S/A级突发催化（按常规量价网格执行）", "hits": []}
    if not target_db.is_file():
        return default_res

    clean_name = (
        name.replace("ETF", "")
        .replace("国泰", "")
        .replace("华夏", "")
        .replace("易方达", "")
        .replace("华泰柏瑞", "")
        .replace("南方", "")
        .strip()
    )
    keywords = [k for k in (code.strip(), clean_name) if len(k) >= 2]
    if not keywords:
        return default_res

    end_dt = (
        datetime.strptime(f"{ref_dt_str} 09:25:00", "%Y-%m-%d %H:%M:%S")
        if ref_dt_str
        else datetime.now()
    )
    start_dt = end_dt - timedelta(hours=36)
    start_s = start_dt.strftime("%Y-%m-%d %H:%M:%S")
    end_s = end_dt.strftime("%Y-%m-%d %H:%M:%S")

    score = 0
    hits: list[str] = []
    used_vector = False

    # 实时查询（ref_dt_str is None）时：按需通过 BAAI/bge-m3 向量库反向检索近 36h 与该标的语义关联的一手原始电报与研报
    if ref_dt_str is None:
        try:
            from core.config import Settings
            from core.embedding import EmbeddingClient
            from core.storage.news_db import NewsRepository

            cfg = Settings.from_env()
            emb = EmbeddingClient(cfg)
            if emb.is_configured():
                repo = NewsRepository(target_db)
                vec_res = repo.search_knowledge(
                    f"{code} {clean_name}",
                    emb,
                    depth_limit=1,
                    flash_limit=2,
                    min_sim_score=0.48,
                    since_hours=36,
                )
                used_vector = True
                for f in vec_res["flashes"]:
                    lvl = f.get("importance") or "B"
                    sent = f.get("sentiment") or "NEUTRAL"
                    w = 2 if lvl == "S" else (1 if lvl == "A" else 0)
                    if sent == "BULL":
                        score += max(1, w)
                    elif sent == "BEAR":
                        score -= max(1, w)
                    if len(hits) < 2:
                        tag = f"[{lvl}]" if lvl in ("S", "A") else ""
                        hits.append(f"{tag}{f['title'][:26]}")
                for d in vec_res["depths"]:
                    if len(hits) < 2:
                        hits.append(f"[研报/{d['author_or_org']}]{d['title'][:24]}")
        except Exception:
            used_vector = False

    if not used_vector:
        try:
            conn = sqlite3.connect(str(target_db), timeout=3.0)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    """
                    SELECT title, content, importance, sentiment, sectors_json, published_at
                    FROM news_flashes
                    WHERE published_at >= ? AND published_at <= ?
                      AND filter_status != 'RULE_SKIPPED'
                      AND importance != 'NOISE'
                    ORDER BY published_at DESC
                    LIMIT 250
                    """,
                    (start_s, end_s),
                ).fetchall()
                for r in rows:
                    blob = f"{r['title']} {r['content']} {r['sectors_json']}"
                    if any(kw in blob for kw in keywords):
                        lvl = r["importance"] or "B"
                        sent = r["sentiment"] or "NEUTRAL"
                        weight = 2 if lvl == "S" else (1 if lvl == "A" else 0)
                        if sent == "BULL":
                            score += max(1, weight)
                        elif sent == "BEAR":
                            score -= max(1, weight)
                        if len(hits) < 2:
                            tag = f"[{lvl}/{sent}]" if lvl in ("S", "A") else ""
                            hits.append(f"{tag}{r['title'][:28]}")

                d_rows = conn.execute(
                    """
                    SELECT title, category, author_or_org
                    FROM depth_articles
                    WHERE published_at >= ? AND published_at <= ?
                    ORDER BY published_at DESC
                    LIMIT 80
                    """,
                    (start_s, end_s),
                ).fetchall()
                for dr in d_rows:
                    d_blob = f"{dr['title']} {dr['category']}"
                    if any(kw in d_blob for kw in keywords):
                        score += 1
                        if len(hits) < 2:
                            hits.append(f"[研报/{dr['author_or_org']}]{dr['title'][:24]}")
            finally:
                conn.close()
        except Exception:
            return default_res

    if score >= 2:
        return {
            "sentiment": "BULL",
            "score": score,
            "summary": f"🔥 近期利多催化共振 ({'；'.join(hits)}) -> 自动上移高抛位防卖飞、拉近低吸位",
            "hits": hits,
        }
    if score <= -2:
        return {
            "sentiment": "BEAR",
            "score": score,
            "summary": f"⚠️ 近期利空预警 ({'；'.join(hits)}) -> 自动拉近反抽高抛位做倒T、压深低吸防飞刀",
            "hits": hits,
        }
    if hits:
        return {
            "sentiment": "NEUTRAL",
            "score": score,
            "summary": f"📰 近期关联资讯 ({'；'.join(hits)})，多空均衡按自适应网格执行",
            "hits": hits,
        }
    return default_res


def calc_cdp_atr_grid(
    full_symbol: str,
    target_trade_date: str | None = None,
    known_open_px: float | None = None,
) -> dict:
    """
    v2.0 自适应近端分位数做 T 网格计算核心：
      1. 剥离隔夜缺口，计算近 5 日(70%) + 近 12 日(30%) 的纯日内真实半振幅与上冲/下探中位数；
      2. 自动区分盘前（昨收锚点）与盘中（今开 + 实时 VWAP 动态重锚定），解决高开/低开后网格脱靶摸不到；
      3. 结合均线多空趋势 + 本地 SQLite 新闻催化库做非对称倾斜，并适配 ETF 0.001 元三位小数精度。
    """
    decimals = get_price_decimals(full_symbol)
    is_etf_bond = is_etf_or_bond_symbol(full_symbol)
    tick_unit = 0.001 if decimals == 3 else 0.01

    start_dt = (datetime.now() - timedelta(days=90)).strftime("%Y%m%d")
    end_dt = datetime.now().strftime("%Y%m%d")
    df = ak.stock_zh_a_hist_tx(
        symbol=full_symbol,
        start_date=start_dt,
        end_date=end_dt,
        adjust="qfq",
    )
    if df.empty or len(df) < 12:
        raise ValueError("历史日线不足 12 根，无法测算日内波幅分布")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    quote = fetch_realtime_quote_and_vwap(full_symbol)
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_hm = datetime.now().strftime("%H:%M")

    # 判断当前实时查询是否正处于今日交易盘中（09:25 ~ 15:00）：
    # 盘中查询必须测算【今天】的做 T 区间（剔除尚未收盘的今日半截 K 线，改用今开+实时 VWAP 重锚定）
    is_live_intraday = (
        target_trade_date is None
        and "09:25" <= now_hm < "15:00"
        and quote["open"] > 0
        and abs(quote["prev_close"] - float(df["close"].iloc[-1])) / max(quote["prev_close"], 0.01) > 0.0001
        or (
            target_trade_date is None
            and "09:25" <= now_hm < "15:00"
            and df["date"].iloc[-1].strftime("%Y-%m-%d") == today_str
        )
    )
    # 更稳健的判定：只要没传回放日、当前时间在 09:25~15:00 之间且腾讯实时盘口今日已开盘（prev_close 对应上一交易日收盘）
    if target_trade_date is None and quote["open"] > 0:
        last_hist_date = df["date"].iloc[-1].strftime("%Y-%m-%d")
        if last_hist_date == today_str and now_hm < "15:00":
            is_live_intraday = True
        elif last_hist_date < today_str and "09:25" <= now_hm < "15:00":
            is_live_intraday = True
        elif last_hist_date < today_str and now_hm >= "15:00":
            # 盘后 15:00 后日线尚未归档时，补齐今日完整收盘 K 线以测算【下一交易日】盘前网格
            df = pd.concat([
                df,
                pd.DataFrame([{
                    "date": pd.Timestamp(today_str),
                    "open": quote["open"],
                    "high": quote["high"],
                    "low": quote["low"],
                    "close": quote["price"],
                    "volume": 0.0,
                }]),
            ], ignore_index=True)
            is_live_intraday = False

    target_day_ohlc = None
    if target_trade_date is not None:
        cutoff_ts = pd.Timestamp(target_trade_date)
        day_match = df[df["date"] == cutoff_ts]
        if not day_match.empty:
            row0 = day_match.iloc[-1]
            target_day_ohlc = {
                "open": float(row0["open"]),
                "high": float(row0["high"]),
                "low": float(row0["low"]),
                "close": float(row0["close"]),
            }
        elif target_trade_date == today_str and quote["open"] > 0:
            target_day_ohlc = {
                "open": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "close": quote["price"],
            }
        df = df[df["date"] < cutoff_ts].reset_index(drop=True)
        if len(df) < 12:
            raise ValueError(f"在 {target_trade_date} 之前可用历史日线不足 12 根，无法回放")
    elif is_live_intraday:
        # 盘中实时测算今日网格时，严格剔除今日未走完的日线，确保基准昨收与历史波幅干净无污染
        df = df[df["date"] < pd.Timestamp(today_str)].reset_index(drop=True)

    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = float(tr.tail(14).mean())
    ma5 = float(c.tail(5).mean())
    ma20 = float(c.tail(min(20, len(c))).mean())

    last_bar = df.iloc[-1]
    base_date = last_bar["date"].strftime("%Y-%m-%d")
    bc = float(last_bar["close"])

    # 核心升级 1：剥离隔夜跳空缺口，统计近 5 日(70%) + 近 12 日(30%) 的纯日内上冲、下探与半振幅中位数
    up_swings = ((h - o) / o).clip(lower=0.0)
    dn_swings = ((o - l) / o).clip(lower=0.0)
    half_amps = ((h - l) / (2.0 * c)).clip(lower=0.0)

    up_typ = 0.70 * float(up_swings.tail(5).median()) + 0.30 * float(up_swings.tail(12).median())
    dn_typ = 0.70 * float(dn_swings.tail(5).median()) + 0.30 * float(dn_swings.tail(12).median())
    half_amp_typ = 0.70 * float(half_amps.tail(5).median()) + 0.30 * float(half_amps.tail(12).median())

    # 融合“相对于开盘的单向波幅”与“全天半振幅”，取约 68% 高概率可触达甜点位（解决过去 14 日均值虚宽摸不到）
    raw_up_band = 0.50 * (0.80 * up_typ) + 0.50 * (0.72 * half_amp_typ)
    raw_dn_band = 0.50 * (0.80 * dn_typ) + 0.50 * (0.72 * half_amp_typ)

    # 核心升级 2：确定当日做 T 中心锚点（盘前用昨收；09:25 开盘后自动用今开/实时分时黄线动态重锚定）
    anchor_mode = f"盘前昨收预估 ({base_date} 收 {fmt_px(bc, decimals)})"
    eff_open = known_open_px
    if eff_open is None and is_live_intraday and quote["open"] > 0:
        eff_open = quote["open"]

    if eff_open is not None and eff_open > 0:
        if is_live_intraday and target_trade_date is None and now_hm >= "09:36" and quote["vwap"] > 0:
            # 盘中连续竞价稳定后：40% 今开 + 50% 实时分时黄线 VWAP + 10% 昨收缺口牵引
            anchor_px = 0.40 * eff_open + 0.50 * quote["vwap"] + 0.10 * bc
            anchor_mode = f"盘中动态重锚 (今开 {fmt_px(eff_open, decimals)} + 黄线 {fmt_px(quote['vwap'], decimals)})"
        else:
            # 09:25 集合竞价出炉 / 历史回放开盘时刻：82% 今开 + 18% 昨收缺口回补牵引（零未来函数）
            anchor_px = 0.82 * eff_open + 0.18 * bc
            anchor_mode = f"今开跳空校准 (今开 {fmt_px(eff_open, decimals)} / 昨收 {fmt_px(bc, decimals)})"
    else:
        anchor_px = bc

    # 核心升级 3：趋势强弱 + 本地新闻库多空催化联合非对称倾斜
    news_info = scan_local_news_catalyst(
        quote["code"],
        quote["name"],
        ref_dt_str=target_trade_date,
    )
    is_bull_trend = anchor_px >= ma20 and ma5 >= ma20 * 0.995
    is_bear_trend = anchor_px < ma20 and anchor_px < ma5

    up_mult, dn_mult = 1.0, 1.0
    if news_info["sentiment"] == "BULL":
        up_mult *= 1.18
        dn_mult *= 0.85
    elif news_info["sentiment"] == "BEAR":
        up_mult *= 0.82
        dn_mult *= 1.22

    if is_bull_trend:
        up_mult *= 1.08
        dn_mult *= 0.90
    elif is_bear_trend:
        # 均线下弱势票反抽高度有限：主动拉近高抛位 sell_1（优先抓反抽做倒T降本），同时压深低吸位防接飞刀
        up_mult *= 0.84
        dn_mult *= 1.14

    min_band_pct = 0.0055 if is_etf_bond else 0.0095
    max_band_pct = 0.0240 if is_etf_bond else 0.0320

    up_pct_1 = float(np.clip(raw_up_band * up_mult, min_band_pct, max_band_pct))
    dn_pct_1 = float(np.clip(raw_dn_band * dn_mult, min_band_pct, max_band_pct))
    up_pct_2 = max(up_pct_1 + (0.0045 if is_etf_bond else 0.0085), up_pct_1 * 1.58)
    dn_pct_2 = max(dn_pct_1 + (0.0045 if is_etf_bond else 0.0085), dn_pct_1 * 1.58)

    center_px = round(anchor_px, decimals)
    # 确保第一档与中轴、第二档与第一档之间至少拉开 >=2 个最小报价单位，绝不因四舍五入重叠
    sell_1 = round(max(center_px + 2 * tick_unit, anchor_px * (1.0 + up_pct_1)), decimals)
    sell_2 = round(max(sell_1 + 2 * tick_unit, anchor_px * (1.0 + up_pct_2)), decimals)
    buy_1 = round(min(center_px - 2 * tick_unit, anchor_px * (1.0 - dn_pct_1)), decimals)
    buy_2 = round(min(buy_1 - 2 * tick_unit, anchor_px * (1.0 - dn_pct_2)), decimals)

    # 分时黄线 VWAP 偏离触发阈值：贴合近端真实半振幅（ETF 最低 0.55%，股票最低 0.90%）
    min_vwap_trig = 0.55 if is_etf_bond else 0.95
    max_vwap_trig = 1.80 if is_etf_bond else 2.15
    vwap_trigger_pct = round(float(np.clip(half_amp_typ * 100.0 * 0.62, min_vwap_trig, max_vwap_trig)), 2)

    return {
        "quote": quote,
        "decimals": decimals,
        "is_etf_bond": is_etf_bond,
        "is_live_intraday": is_live_intraday,
        "base_date": base_date,
        "base_close": bc,
        "anchor_px": center_px,
        "anchor_mode": anchor_mode,
        "atr14": atr14,
        "atr_pct": atr14 / bc * 100.0,
        "recent_amp_pct": half_amp_typ * 200.0,
        "ma5": ma5,
        "ma20": ma20,
        "is_bull_trend": is_bull_trend,
        "is_bear_trend": is_bear_trend,
        "news_catalyst": news_info,
        "cdp": center_px,
        "sell_1": sell_1,
        "sell_2": sell_2,
        "buy_1": buy_1,
        "buy_2": buy_2,
        "vwap_trigger_pct": vwap_trigger_pct,
        "target_day_ohlc": target_day_ohlc,
    }


def print_t0_plan(grid: dict, total_shares: int) -> None:
    """打印可直接用于实盘盯盘或券商【回落卖/拐头买条件单】的 v2.0 做 T 计划表。"""
    q = grid["quote"]
    dec = grid["decimals"]
    anc = grid["anchor_px"]
    bc = grid["base_close"]
    t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100

    if grid["is_bull_trend"]:
        trend_state = "🟢 多头趋势（网格已上倾：宜回踩低吸做【正T】为主，高抛等冲高拐头防卖飞）"
    elif grid["is_bear_trend"]:
        trend_state = "🟡 均线下弱势（网格已下倾：宜反抽优先做【倒T先卖】降成本，低吸严等右侧止跌）"
    else:
        trend_state = "🔵 震荡箱体（上下均衡：脉冲滞涨高抛、急杀企稳低吸）"

    vwap_bias = (q["price"] - q["vwap"]) / q["vwap"] * 100.0 if q["vwap"] > 0 else 0.0
    news_cat = grid["news_catalyst"]

    print(f"\n================ ⚡ v2.0 自适应日内做 T 作战卡：{q['name']} ({q['code']}) ================")
    print(
        f"  📌 实时状态：现价={fmt_px(q['price'], dec)} ({q['pct']:+.2f}%) | "
        f"分时黄线(VWAP)={fmt_px(q['vwap'], dec)} (偏离黄线 {vwap_bias:+.2f}%)"
    )
    print(
        f"  📏 真实股性：近端日内中位全振幅={grid['recent_amp_pct']:.2f}% (14日含缺口ATR={grid['atr_pct']:.1f}%) | "
        f"黄线乖离阈值=±{grid['vwap_trigger_pct']:.2f}%"
    )
    print(f"  🧭 趋势定调：{trend_state}")
    print(f"  📰 新闻联动：{news_cat['summary']}")
    print(f"  📦 仓位分配：底仓 {total_shares} 股 -> 建议单笔做 T 机动股数：【{t_shares} 股】（14:50 前还原总股数）")

    print(f"\n---------------- 🎯 做 T 目标区间 [{grid['anchor_mode']}] ----------------")
    print(
        f"  🔴 【第二强压高抛位】：{fmt_px(grid['sell_2'], dec)} 元 "
        f"(较中轴 {(grid['sell_2']/anc-1)*100:+.2f}% / 较昨收 {(grid['sell_2']/bc-1)*100:+.2f}%)"
    )
    print(
        f"  🟠 【第一常规高抛位】：{fmt_px(grid['sell_1'], dec)} 元 "
        f"(较中轴 {(grid['sell_1']/anc-1)*100:+.2f}% / 较昨收 {(grid['sell_1']/bc-1)*100:+.2f}%) -> 触线后1分钟拐头回落卖 {t_shares} 股"
    )
    print(f"  ⚪ 【动态平 T 中轴线】：{fmt_px(grid['cdp'], dec)} 元 (回踩分时黄线或中轴平仓落袋)")
    print(
        f"  🟢 【第一常规低吸位】：{fmt_px(grid['buy_1'], dec)} 元 "
        f"(较中轴 {(grid['buy_1']/anc-1)*100:+.2f}% / 较昨收 {(grid['buy_1']/bc-1)*100:+.2f}%) -> 触线后止跌拐头向上买 {t_shares} 股"
    )
    print(
        f"  🔵 【第二深水低吸位】：{fmt_px(grid['buy_2'], dec)} 元 "
        f"(较中轴 {(grid['buy_2']/anc-1)*100:+.2f}% / 较昨收 {(grid['buy_2']/bc-1)*100:+.2f}%)"
    )

    fee_est = calc_a_share_t0_fee(grid["sell_1"], grid["cdp"], t_shares, grid["is_etf_bond"])
    expected_gross = (grid["sell_1"] - grid["cdp"]) * t_shares
    print(
        f"\n  💰 单趟半程 T 预估净利：约 {expected_gross - fee_est:.1f} 元（摩擦税费约 {fee_est:.1f} 元）\n"
        f"  🛡️ 右侧执行纪律：推荐用券商【回落卖出 / 反弹买入】拐点条件单，早盘前 12 分钟单边急跌不盲接，反走超 1.5% 纪律纠错平 T。"
    )


def fetch_5day_intraday_minutes(full_symbol: str) -> dict[str, list[dict]]:
    """
    从腾讯免限流 5 日分时接口拉取最近 5 个交易日的 1 分钟级分时序列，并逐分钟还原真实分时黄线（VWAP）。
    """
    url = f"https://web.ifzq.gtimg.cn/appstock/app/day/query?code={full_symbol}"
    resp = requests.get(url, timeout=10)
    payload = resp.json()
    day_list = payload.get("data", {}).get(full_symbol, {}).get("data", [])
    if not day_list:
        raise ValueError(f"未能从腾讯分时接口获取到 {full_symbol} 的近 5 日分钟数据")

    result: dict[str, list[dict]] = {}
    for day_item in day_list:
        raw_ymd = str(day_item.get("date", "")).strip()
        raw_rows = day_item.get("data", [])
        if len(raw_ymd) != 8 or not raw_rows:
            continue

        iso_date = f"{raw_ymd[:4]}-{raw_ymd[4:6]}-{raw_ymd[6:8]}"
        parsed_tmp = []
        for line in raw_rows:
            parts = str(line).split()
            if len(parts) < 4:
                continue
            hhmm = parts[0]
            if hhmm < "0930" or hhmm > "1500":
                continue
            parsed_tmp.append((hhmm, float(parts[1]), float(parts[2]), float(parts[3])))

        if not parsed_tmp:
            continue

        day_low = min(x[1] for x in parsed_tmp)
        day_high = max(x[1] for x in parsed_tmp)
        end_vol, end_amt = parsed_tmp[-1][2], parsed_tmp[-1][3]
        vol_mult = 100.0
        if end_vol > 0 and end_amt > 0:
            for cand_mult in (100.0, 10.0, 1.0):
                cand_vwap = end_amt / (end_vol * cand_mult)
                if day_low * 0.98 <= cand_vwap <= day_high * 1.02:
                    vol_mult = cand_mult
                    break

        bars: list[dict] = []
        for hhmm, px, cum_vol, cum_amt in parsed_tmp:
            vwap = (cum_amt / (cum_vol * vol_mult)) if (cum_vol > 0 and cum_amt > 0) else px
            if not (day_low * 0.95 <= vwap <= day_high * 1.05):
                vwap = px
            bars.append({
                "time": f"{hhmm[:2]}:{hhmm[2:]}",
                "hhmm": hhmm,
                "price": px,
                "vwap": vwap,
                "bias_pct": (px - vwap) / vwap * 100.0 if vwap > 0 else 0.0,
            })

        bars.sort(key=lambda x: x["hhmm"])
        result[iso_date] = bars

    return dict(sorted(result.items()))


def calc_a_share_t0_fee(sell_px: float, buy_px: float, shares: int, is_etf_or_bond: bool = False) -> float:
    """计算 A 股（含万五印花税+最低5元佣金）或场内 ETF/转债（免印花税、万一低佣）单次做 T 闭环真实税费。"""
    sell_amt = sell_px * shares
    buy_amt = buy_px * shares
    if is_etf_or_bond:
        return (sell_amt + buy_amt) * 0.0001
    stamp_duty = sell_amt * 0.0005
    comm_sell = max(5.0, sell_amt * 0.00015)
    comm_buy = max(5.0, buy_amt * 0.00015)
    return stamp_duty + comm_sell + comm_buy


def simulate_single_day_t0(
    full_symbol: str,
    target_date: str,
    bars: list[dict],
    total_shares: int,
    verbose: bool = True,
) -> dict:
    """
    在目标日真实的 1 分钟分时序列上，零未来函数回放 v2.0 做 T 策略：
      - 严格仅用 `< target_date` 的历史日线 + 当日 `09:25` 已知开盘价 `bars[0]['price']` 构建自适应重锚定网格；
      - 对比两种执行逻辑：
        🅰️ 【自适应重锚网格 + 右侧拐点条件单（推荐主策略）】：触达 `sell_1`/`buy_1` 后进入监控态，
           冲高回落拐头再高抛、止跌企稳拐头再低吸（完美规避 `09:30~09:42` 单边瀑布接飞刀），带反向破位硬止损；
        🅱️ 【动态分时黄线 VWAP 乖离拐头盯盘】：偏离实时分时黄线达自适应阈值且分钟拐头时入场，回归黄线落袋。
    """
    open_bar = bars[0]
    grid = calc_cdp_atr_grid(
        full_symbol,
        target_trade_date=target_date,
        known_open_px=open_bar["price"],
    )
    q = grid["quote"]
    dec = grid["decimals"]
    bc = grid["base_close"]
    anc = grid["anchor_px"]
    is_etf_bond = grid["is_etf_bond"]
    t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100

    close_bar = bars[-1]
    high_bar = max(bars, key=lambda b: b["price"])
    low_bar = min(bars, key=lambda b: b["price"])
    day_ohlc = grid.get("target_day_ohlc")
    true_high = max(high_bar["price"], day_ohlc["high"]) if day_ohlc else high_bar["price"]
    true_low = min(low_bar["price"], day_ohlc["low"]) if day_ohlc else low_bar["price"]

    stable_bars = [b for b in bars if "0935" <= b["hhmm"] <= "1455"] or bars
    max_pos_bias_bar = max(stable_bars, key=lambda b: b["bias_pct"])
    max_neg_bias_bar = min(stable_bars, key=lambda b: b["bias_pct"])
    force_exit_bar = next((b for b in bars if b["hhmm"] >= "1450"), close_bar)

    tick_unit = 0.001 if dec == 3 else 0.01
    min_profit_pct = 0.0045 if is_etf_bond else 0.0075
    long_stop_loss_pct = 0.0120 if is_etf_bond else 0.0160
    rebound_confirm_diff = max(2 * tick_unit, anc * (0.0020 if is_etf_bond else 0.0030))
    pullback_confirm_diff = max(2 * tick_unit, anc * (0.0018 if is_etf_bond else 0.0025))

    def _close_short_leg(start_idx: int, entry_px: float) -> tuple[dict, float, str]:
        """
        倒 T 高抛后寻机买回：不盘中追高买在尖峰（避免冲高回落双面挨耳光），
        耐心等待回踩分时黄线/中轴落袋，若全天强势不回踩则在 14:50 收盘前纪律接回还原底仓。
        """
        target_cap = min(entry_px - 2 * tick_unit, entry_px * (1.0 - min_profit_pct))
        trough_after = entry_px
        armed_tp = False
        for fb in bars[start_idx + 1 :]:
            if fb["hhmm"] > "1450":
                break
            px = fb["price"]
            if px <= target_cap and (px <= fb["vwap"] + tick_unit or px <= anc):
                if is_etf_bond:
                    return fb, px, f"回踩分时黄线({fmt_px(fb['vwap'], dec)})/中轴止盈接回"
                armed_tp = True
                trough_after = min(trough_after, px)
            elif armed_tp:
                trough_after = min(trough_after, px)
            if armed_tp and px >= trough_after + max(tick_unit, trough_after * 0.0012):
                return fb, px, f"回踩黄线({fmt_px(fb['vwap'], dec)})/中轴止跌拐头买回"
        return force_exit_bar, force_exit_bar["price"], "14:50 收盘前纪律买回还原"

    def _close_long_leg(start_idx: int, entry_px: float) -> tuple[dict, float, str]:
        """正 T 低吸（额外动用资金加了机动仓）后寻机高抛：反抽分时黄线/中轴止盈，跌破硬止损立即断腕防深套。"""
        target_cap = max(entry_px + 2 * tick_unit, entry_px * (1.0 + min_profit_pct))
        stop_cap = entry_px * (1.0 - long_stop_loss_pct)
        peak_after = entry_px
        armed_tp = False
        for fb in bars[start_idx + 1 :]:
            if fb["hhmm"] > "1450":
                break
            px = fb["price"]
            if px <= stop_cap:
                return fb, px, f"跌破正T硬止损线(-{long_stop_loss_pct*100:.1f}%)断腕防单边深套"
            if px >= target_cap and (px >= fb["vwap"] - tick_unit or px >= anc):
                if is_etf_bond:
                    return fb, px, f"反抽分时黄线({fmt_px(fb['vwap'], dec)})/中轴止盈卖出"
                armed_tp = True
                peak_after = max(peak_after, px)
            elif armed_tp:
                peak_after = max(peak_after, px)
            if armed_tp and px <= peak_after - max(tick_unit, peak_after * 0.0012):
                return fb, px, f"反抽黄线({fmt_px(fb['vwap'], dec)})/中轴滞涨拐头止盈"
        return force_exit_bar, force_exit_bar["price"], "14:50 收盘前纪律卖出还原（不过夜）"

    # ---------------- 策略 A：v2.0 自适应重锚网格 + 黄线乖离共振 + 右侧拐点确认 ----------------
    static_trade = None
    trig = grid["vwap_trigger_pct"]
    armed_sell = False
    sell_peak = 0.0
    armed_buy = False
    buy_trough = 1e9
    running_high = open_bar["price"]

    for idx, b in enumerate(bars):
        px = b["price"]
        running_high = max(running_high, px)
        if b["hhmm"] < "0936" or b["hhmm"] > "1425":
            continue

        # 1) 高抛监控：触及 sell_1 且白线真正甩开分时黄线（乖离 >= 0.85*阈值，过滤贴黄线稳步推升），冲高回落 >=2 跳即卖出
        if px >= grid["sell_1"] and b["bias_pct"] >= trig * 0.85:
            armed_sell = True
            sell_peak = max(sell_peak, px)
        elif armed_sell:
            sell_peak = max(sell_peak, px)

        if armed_sell and px <= sell_peak - pullback_confirm_diff and px < bars[idx - 1]["price"]:
            exit_bar, exit_px, exit_rsn = _close_short_leg(idx, px)
            fee = calc_a_share_t0_fee(px, exit_px, t_shares, is_etf_bond)
            gross = (px - exit_px) * t_shares
            static_trade = {
                "mode": "倒T（高抛带+黄线乖离共振拐头卖 -> 回踩买回）",
                "entry_time": b["time"],
                "entry_px": px,
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_rsn,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break

        # 2) 低吸监控：开盘即全天最高且黄线始终压在水下的单边瀑布日严禁做正 T 接飞刀
        is_waterfall = running_high <= open_bar["price"] * 1.003 and b["vwap"] < open_bar["price"] * 0.993
        if "0942" <= b["hhmm"] <= "1330" and not is_waterfall:
            if px <= grid["buy_1"] and b["bias_pct"] <= -trig * 0.65:
                armed_buy = True
                buy_trough = min(buy_trough, px)
            elif armed_buy:
                buy_trough = min(buy_trough, px)

            if (
                armed_buy
                and px >= buy_trough + rebound_confirm_diff
                and px > bars[idx - 1]["price"]
                and bars[idx - 1]["price"] >= buy_trough
            ):
                exit_bar, exit_px, exit_rsn = _close_long_leg(idx, px)
                fee = calc_a_share_t0_fee(exit_px, px, t_shares, is_etf_bond)
                gross = (exit_px - px) * t_shares
                static_trade = {
                    "mode": "正T（低吸带+急杀乖离止跌拐头买 -> 反抽卖出）",
                    "entry_time": b["time"],
                    "entry_px": px,
                    "exit_time": exit_bar["time"],
                    "exit_px": exit_px,
                    "exit_reason": exit_rsn,
                    "gross": gross,
                    "fee": fee,
                    "net": gross - fee,
                }
                break

    # ---------------- 策略 B：盘中分时黄线（VWAP）自适应乖离 + 右侧拐点盯盘 ----------------
    vwap_trade = None
    v_armed_sell = False
    v_peak = 0.0
    v_armed_buy = False
    v_trough = 1e9
    v_run_high = open_bar["price"]

    for idx, b in enumerate(bars):
        px = b["price"]
        v_run_high = max(v_run_high, px)
        if b["hhmm"] < "0936" or b["hhmm"] > "1425":
            continue

        if b["bias_pct"] >= trig:
            v_armed_sell = True
            v_peak = max(v_peak, px)
        elif v_armed_sell:
            v_peak = max(v_peak, px)

        if v_armed_sell and px <= v_peak - pullback_confirm_diff and px < bars[idx - 1]["price"]:
            exit_bar, exit_px, exit_rsn = _close_short_leg(idx, px)
            fee = calc_a_share_t0_fee(px, exit_px, t_shares, is_etf_bond)
            gross = (px - exit_px) * t_shares
            vwap_trade = {
                "mode": "倒T（偏离黄线滞涨拐头卖 -> 回归黄线买回）",
                "entry_time": b["time"],
                "entry_px": px,
                "entry_vwap": b["vwap"],
                "entry_bias": b["bias_pct"],
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_rsn,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break

        is_v_waterfall = v_run_high <= open_bar["price"] * 1.003 and b["vwap"] < open_bar["price"] * 0.993
        if "0942" <= b["hhmm"] <= "1330" and not is_v_waterfall:
            if b["bias_pct"] <= -trig:
                v_armed_buy = True
                v_trough = min(v_trough, px)
            elif v_armed_buy:
                v_trough = min(v_trough, px)

            if (
                v_armed_buy
                and px >= v_trough + rebound_confirm_diff
                and px > bars[idx - 1]["price"]
                and bars[idx - 1]["price"] >= v_trough
            ):
                exit_bar, exit_px, exit_rsn = _close_long_leg(idx, px)
                fee = calc_a_share_t0_fee(exit_px, px, t_shares, is_etf_bond)
                gross = (exit_px - px) * t_shares
                vwap_trade = {
                    "mode": "正T（急跌偏离黄线止跌买 -> 反抽黄线卖出）",
                    "entry_time": b["time"],
                    "entry_px": px,
                    "entry_vwap": b["vwap"],
                    "entry_bias": b["bias_pct"],
                    "exit_time": exit_bar["time"],
                    "exit_px": exit_px,
                    "exit_reason": exit_rsn,
                    "gross": gross,
                    "fee": fee,
                    "net": gross - fee,
                }
                break

    zones_touched = []
    if true_high >= grid["sell_2"]:
        zones_touched.append("冲破【第二强压高抛位】")
    elif true_high >= grid["sell_1"]:
        zones_touched.append("精准命中【第一常规高抛位】")
    else:
        zones_touched.append("上方未及【第一高抛位】")

    if true_low <= grid["buy_2"]:
        zones_touched.append("下探刺破【第二深水低吸位】")
    elif true_low <= grid["buy_1"]:
        zones_touched.append("精准命中【第一常规低吸位】")
    else:
        zones_touched.append("下方未及【第一低吸位】")

    if verbose:
        print(
            f"\n================ 🧪 v2.0 日内做 T 实盘回放：{q['name']} ({q['code']}) | 验证日: {target_date} ================"
        )
        print(
            f"  📅 零未来函数基准：昨收({grid['base_date']})={fmt_px(bc, dec)} | 今开={fmt_px(open_bar['price'], dec)} "
            f"({(open_bar['price']/bc-1)*100:+.2f}%) | 近端中位振幅={grid['recent_amp_pct']:.2f}% | 黄线阈值=±{trig:.2f}%"
        )
        print(f"  📰 历史时点新闻联动：{grid['news_catalyst']['summary']}")
        print(
            f"  🎯 v2.0 开盘自适应重锚网格 [{grid['anchor_mode']}]：\n"
            f"     🔴 第二强压高抛位: {fmt_px(grid['sell_2'], dec)} (较中轴 {(grid['sell_2']/anc-1)*100:+.2f}% / 较昨收 {(grid['sell_2']/bc-1)*100:+.2f}%)\n"
            f"     🟠 第一常规高抛位: {fmt_px(grid['sell_1'], dec)} (较中轴 {(grid['sell_1']/anc-1)*100:+.2f}% / 较昨收 {(grid['sell_1']/bc-1)*100:+.2f}%)\n"
            f"     ⚪ 动态平 T 中轴线: {fmt_px(grid['cdp'], dec)} (较昨收 {(grid['cdp']/bc-1)*100:+.2f}%)\n"
            f"     🟢 第一常规低吸位: {fmt_px(grid['buy_1'], dec)} (较中轴 {(grid['buy_1']/anc-1)*100:+.2f}% / 较昨收 {(grid['buy_1']/bc-1)*100:+.2f}%)\n"
            f"     🔵 第二深水低吸位: {fmt_px(grid['buy_2'], dec)} (较中轴 {(grid['buy_2']/anc-1)*100:+.2f}% / 较昨收 {(grid['buy_2']/bc-1)*100:+.2f}%)"
        )
        print(
            f"\n  📈 {target_date} 真实 1 分钟走势（最高 {fmt_px(true_high, dec)} / 最低 {fmt_px(true_low, dec)} / 收盘 {fmt_px(close_bar['price'], dec)}）：\n"
            f"     区间触达：{'，且'.join(zones_touched)} | 最大正负黄线乖离：[{max_neg_bias_bar['bias_pct']:+.2f}%, {max_pos_bias_bar['bias_pct']:+.2f}%]"
        )

        print(f"\n  ---------------- 🅰️ 主策略：【自适应重锚网格 + 右侧拐点确认】（机动 {t_shares} 股） ----------------")
        if static_trade is not None:
            st = static_trade
            print(
                f"     ✅ 成交！{st['mode']}\n"
                f"     - 开仓：{st['entry_time']} @ {fmt_px(st['entry_px'], dec)} 元 -> 平仓：{st['exit_time']} @ {fmt_px(st['exit_px'], dec)} 元（{st['exit_reason']}）\n"
                f"     - 账单：毛利 {st['gross']:+.1f} 元 - 税费 {st['fee']:.1f} 元 = 【净赚 {st['net']:+.1f} 元】（底仓每股降本 {st['net']/total_shares:+.4f} 元）"
            )
        else:
            print("     ⏸️ 未触发右侧入场（全天窄幅震荡或识别为单边开盘瀑布自动空手避险，0 磨损）。")

        print(f"\n  ---------------- 🅱️ 辅策略：【动态分时黄线 VWAP 乖离拐点】（阈值 ±{trig:.2f}%） ----------------")
        if vwap_trade is not None:
            vt = vwap_trade
            print(
                f"     ✅ 成交！{vt['mode']}\n"
                f"     - 开仓：{vt['entry_time']} @ {fmt_px(vt['entry_px'], dec)} (黄线 {fmt_px(vt['entry_vwap'], dec)}, 乖离 {vt['entry_bias']:+.2f}%) -> "
                f"平仓：{vt['exit_time']} @ {fmt_px(vt['exit_px'], dec)}（{vt['exit_reason']}）\n"
                f"     - 账单：毛利 {vt['gross']:+.1f} 元 - 税费 {vt['fee']:.1f} 元 = 【净赚 {vt['net']:+.1f} 元】"
            )
        else:
            print("     ⏸️ 未触发黄线乖离拐头信号。")

    return {
        "date": target_date,
        "grid": grid,
        "base_date": grid["base_date"],
        "base_close": bc,
        "anchor_px": anc,
        "high": true_high,
        "low": true_low,
        "close": close_bar["price"],
        "sell_1": grid["sell_1"],
        "cdp": grid["cdp"],
        "buy_1": grid["buy_1"],
        "band_touched": (true_high >= grid["sell_1"] or true_low <= grid["buy_1"]),
        "static_net": static_trade["net"] if static_trade else 0.0,
        "static_triggered": static_trade is not None,
        "vwap_net": vwap_trade["net"] if vwap_trade else 0.0,
        "vwap_triggered": vwap_trade is not None,
    }


def run_replay_mode(full_symbol: str, replay_arg: str, total_shares: int) -> None:
    """执行单日或近 5 个交易日连续分时做 T 回放，输出区间触达率、右侧成交率与扣费净收益汇总。"""
    five_days = fetch_5day_intraday_minutes(full_symbol)
    available_dates = list(five_days.keys())
    arg_clean = replay_arg.strip().lower()

    if arg_clean in ("5d", "all", "5"):
        # 若最后一个交易日尚在早盘刚开盘阶段（不足 60 分钟），仅对已走出主体的交易日做闭环收益统计，并单独展示今日实时网格
        completed_dates = [d for d in available_dates if len(five_days[d]) >= 60]
        if not completed_dates:
            completed_dates = available_dates
        print(
            f"\n📊 正在连续回放最近 {len(completed_dates)} 个交易日 ({completed_dates[0]} ~ {completed_dates[-1]}) 的 v2.0 做 T 效果..."
        )
        records = [
            simulate_single_day_t0(full_symbol, dt, five_days[dt], total_shares, verbose=True)
            for dt in completed_dates
        ]
        touch_cnt = sum(1 for r in records if r["band_touched"])
        s_cnt = sum(1 for r in records if r["static_triggered"])
        v_cnt = sum(1 for r in records if r["vwap_triggered"])
        s_sum = sum(r["static_net"] for r in records)
        v_sum = sum(r["vwap_net"] for r in records)
        print(
            f"\n================ 🏁 v2.0 近 {len(records)} 个交易日实测成绩单（底仓 {total_shares} 股） ================\n"
            f"  🎯 网格区间触达率：{touch_cnt}/{len(records)} 天 ({touch_cnt/len(records)*100:.0f}%)\n"
            f"  🅰️ 自适应网格+右侧拐点：成交 {s_cnt}/{len(records)} 天 | 累计扣费净收益：【{s_sum:+.1f} 元】（每股降本 {s_sum/total_shares:+.4f} 元）\n"
            f"  🅱️ 动态分时黄线拐点  ：成交 {v_cnt}/{len(records)} 天 | 累计扣费净收益：【{v_sum:+.1f} 元】（每股降本 {v_sum/total_shares:+.4f} 元）"
        )
        return

    if arg_clean in ("today", "latest", ""):
        target_dt = available_dates[-1]
    else:
        norm = arg_clean.replace("/", "-")
        if len(norm) == 8 and norm.isdigit():
            norm = f"{norm[:4]}-{norm[4:6]}-{norm[6:8]}"
        if norm not in five_days:
            raise ValueError(f"免费 1 分钟分时接口仅保留最近 5 个交易日 {available_dates}，不支持回放 {norm}")
        target_dt = norm

    simulate_single_day_t0(full_symbol, target_dt, five_days[target_dt], total_shares, verbose=True)


def watch_intraday_vwap(full_symbol: str, grid: dict, interval_sec: int, push_feishu: bool) -> None:
    """盘中实时盯盘循环：监控现价与自适应网格及分时黄线（VWAP）的实时碰撞与拐头信号。"""
    trigger_pct = grid["vwap_trigger_pct"]
    dec = grid["decimals"]
    notifier = None
    if push_feishu:
        from core.config import Settings
        from core.notify.feishu import FeishuNotifier

        notifier = FeishuNotifier(Settings.from_env())

    print(
        f"\n👀 已启动 v2.0 盘中分时盯盘模式（每 {interval_sec} 秒刷新 | 黄线偏离阈值: ±{trigger_pct:.2f}%，按 Ctrl+C 停止）..."
    )
    last_alert_tag = ""

    while True:
        try:
            grid = calc_cdp_atr_grid(full_symbol)
            q = grid["quote"]
            px, vwap = q["price"], q["vwap"]
            bias_vwap = (px - vwap) / vwap * 100.0 if vwap > 0 else 0.0
            now_t = datetime.now().strftime("%H:%M:%S")

            alert_msg = ""
            alert_tag = ""
            if px >= grid["sell_2"] or bias_vwap >= trigger_pct * 1.35:
                alert_tag = "SELL_2"
                alert_msg = (
                    f"🔴【第二强压高抛信号】{q['name']} 现价 {fmt_px(px, dec)} ({q['pct']:+.2f}%)，"
                    f"刺破强压位 {fmt_px(grid['sell_2'], dec)} / 高出黄线({fmt_px(vwap, dec)}) {bias_vwap:+.2f}%！等 1 分钟滞涨拐头卖出。"
                )
            elif px >= grid["sell_1"] or bias_vwap >= trigger_pct:
                alert_tag = "SELL_1"
                alert_msg = (
                    f"🟠【第一高抛预备信号】{q['name']} 现价 {fmt_px(px, dec)} ({q['pct']:+.2f}%)，"
                    f"已进高抛带 {fmt_px(grid['sell_1'], dec)} / 偏离黄线({fmt_px(vwap, dec)}) {bias_vwap:+.2f}%，拐头回落即可高抛。"
                )
            elif px <= grid["buy_2"] or bias_vwap <= -trigger_pct * 1.35:
                alert_tag = "BUY_2"
                alert_msg = (
                    f"🔵【深水低吸预备信号】{q['name']} 现价 {fmt_px(px, dec)} ({q['pct']:+.2f}%)，"
                    f"打到深水支撑 {fmt_px(grid['buy_2'], dec)} / 低于黄线({fmt_px(vwap, dec)}) {bias_vwap:+.2f}%，止跌拐头可接正T。"
                )
            elif px <= grid["buy_1"] or bias_vwap <= -trigger_pct:
                alert_tag = "BUY_1"
                alert_msg = (
                    f"🟢【第一低吸预备信号】{q['name']} 现价 {fmt_px(px, dec)} ({q['pct']:+.2f}%)，"
                    f"已进低吸带 {fmt_px(grid['buy_1'], dec)} / 低于黄线({fmt_px(vwap, dec)}) {bias_vwap:+.2f}%，严等止跌拐头再买。"
                )

            print(
                f"  [{now_t}] {q['name']} 现价={fmt_px(px, dec)} ({q['pct']:+.2f}%) | "
                f"黄线={fmt_px(vwap, dec)} ({bias_vwap:+.2f}%) | "
                f"今日网格=[{fmt_px(grid['buy_1'], dec)} ~ {fmt_px(grid['sell_1'], dec)}]"
            )

            if alert_msg and alert_tag != last_alert_tag:
                last_alert_tag = alert_tag
                print(f"\n  🔔 {alert_msg}\n")
                if notifier is not None:
                    notifier.send_text(f"{alert_msg}\n时间：{now_t}\n平T回补锚点：{fmt_px(vwap, dec)} 元")
            elif not alert_msg and abs(bias_vwap) < trigger_pct * 0.5:
                last_alert_tag = ""

            time.sleep(interval_sec)
        except KeyboardInterrupt:
            print("\n已停止盘中盯盘。")
            break
        except Exception as exc:
            print(f"  [网络重试] {exc}")
            time.sleep(interval_sec)


def main() -> None:
    """命令行主入口。"""
    parser = argparse.ArgumentParser(description="v2.0 A股/ETF持仓日内做T自适应分位测算与新闻联动盯盘助手")
    parser.add_argument("symbol", help="6位股票/ETF/可转债代码（例如 301536 / 002709 / 515880）")
    parser.add_argument("--shares", type=int, default=1000, help="当前持有的底仓股数/份数（默认 1000，ETF 建议填 10000+）")
    parser.add_argument("--watch", action="store_true", help="开启盘中实时分时黄线与自适应网格碰撞盯盘")
    parser.add_argument("--interval", type=int, default=20, help="盯盘刷新间隔秒数（默认 20 秒）")
    parser.add_argument("--feishu", action="store_true", help="盘中触发高抛/低吸信号时同步推送到飞书")
    parser.add_argument(
        "--replay",
        nargs="?",
        const="today",
        default=None,
        help="零未来函数回放验效：默认回放最新交易日，也可传 '5d' 连测近5天或指定日期 YYYY-MM-DD",
    )
    args = parser.parse_args()

    full_sym = to_full_symbol(args.symbol)
    if args.replay is not None:
        run_replay_mode(full_sym, args.replay, args.shares)
        return

    grid = calc_cdp_atr_grid(full_sym)
    print_t0_plan(grid, args.shares)

    if args.watch:
        watch_intraday_vwap(full_sym, grid, max(5, args.interval), args.feishu)


if __name__ == "__main__":
    main()
