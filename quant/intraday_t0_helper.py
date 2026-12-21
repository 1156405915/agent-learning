#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A 股持仓日内做 T（高抛低吸降成本）定量测算与盘中分时 VWAP 监控脚本。

支持两种实战模式：
  1. 【盘前挂单价测算模式】（默认）：
     结合经典 CDP 逆势枢轴点系统与 14 日 ATR 真实波幅，自动算出下一交易日的：
       - 第一/第二高抛压力价（倒 T 先卖点）
       - 第一/第二低吸支撑价（正 T 先买点）
       - 建议单次做 T 股数（底仓 30%~40% 整手）与防卖飞/防深套熔断边界
     用法示例：python quant/intraday_t0_helper.py 301536 --shares 1000

  2. 【盘中实时分时盯盘报警模式】（加 --watch 参数）：
     交易时段每 N 秒拉取一次腾讯实时盘口，实时计算分时黄线（VWAP = 累计成交额 / 累计成交股数）与分时乖离率；
     一旦脉冲急拉大幅偏离分时均价线（高抛信号）或恐慌急杀大幅低于分时均价线（低吸信号），立即报警并可选推送飞书！
     用法示例：python quant/intraday_t0_helper.py 301536 --shares 1000 --watch --feishu

  3. 【历史/今日实战回放验效模式】（加 --replay 参数）：
     严格截取目标交易日之前（T-1，即“上一交易日/昨天”）的日线算出盘前做 T 区间，再拉取目标日真实的 1 分钟级分时数据（09:30~15:00），
     逐分钟回放【静态盘前网格挂单】与【动态分时黄线 VWAP 乖离盯盘】两种策略的真实触发点、平仓点与扣税费净收益。
     用法示例：
       python quant/intraday_t0_helper.py 301536 --shares 1000 --replay
       python quant/intraday_t0_helper.py 301536 --shares 1000 --replay 5d
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys
import time
import akshare as ak
import pandas as pd
import requests

# 将项目根目录加入模块路径，以便盘中报警时可直接复用 core.notify.feishu 推送飞书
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


def fetch_realtime_quote_and_vwap(full_symbol: str) -> dict:
    """
    拉取腾讯实时盘口并精确计算当前分时黄线均价（VWAP = 当日累计成交总额 / 当日累计成交总股数）。
    注：ETF/可转债与普通 A 股的成交量单位系数可能不同，通过判断 VWAP 是否落在当日 [最低价, 最高价] 区间自动校准单位。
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
    vol_lots = float(p[36] or 0)        # 成交量（通常单位为手=100股，转债为张/手）
    amt_wan = float(p[37] or 0)         # 成交额（单位：万元）
    pct = float(p[32] or 0)

    # 自动校准分时均价线 VWAP，确保股票(100股/手)、可转债(10张/手)和ETF均精确匹配软件黄线
    vwap = price
    if vol_lots > 0 and amt_wan > 0:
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


def calc_cdp_atr_grid(full_symbol: str, target_trade_date: str | None = None) -> dict:
    """
    拉取最近 40+ 个交易日前复权日线，结合华尔街经典 CDP 日内逆势系统与 14 日 ATR 真实波幅，
    计算量身定制的日内做 T 高抛低吸网格价位。

    参数:
      full_symbol: 带 sh/sz/bj 前缀的证券代码。
      target_trade_date: 可选的目标做 T 日期（如 '2026-12-21'）。传入时会严格剔除该日及之后的日线，
                         仅使用 T-1（上一交易日）及更早的数据测算网格，杜绝回测未来函数。
    返回:
      包含基准收盘价、ATR14、CDP 中轴、两档高抛/低吸网格及分时 VWAP 报警阈值的字典。
    """
    start_dt = (datetime.now() - timedelta(days=110)).strftime("%Y%m%d")
    end_dt = datetime.now().strftime("%Y%m%d")
    df = ak.stock_zh_a_hist_tx(
        symbol=full_symbol,
        start_date=start_dt,
        end_date=end_dt,
        adjust="qfq",
    )
    if df.empty or len(df) < 16:
        raise ValueError("历史日线不足 16 根，无法计算 ATR 波幅")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    quote = fetch_realtime_quote_and_vwap(full_symbol)
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_hm = datetime.now().strftime("%H:%M")
    # 仅在盘后测算“下一交易日”计划（未指定历史回放日）且当日 K 线尚未归档时，才用实时收盘盘口补齐今日 K 线
    if (
        target_trade_date is None
        and df["date"].iloc[-1].strftime("%Y-%m-%d") != today_str
        and now_hm >= "14:55"
        and quote["open"] > 0
    ):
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

    if target_trade_date is not None:
        # 先提取目标交易日当天的日线真实最高/最低价（用于对比1分钟收盘快照未能捕捉到的秒级脉冲尖峰）
        cutoff_ts = pd.Timestamp(target_trade_date)
        day_match = df[df["date"] == cutoff_ts]
        target_day_ohlc = None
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

        # 严格截断至目标交易日之前（< T），确保盘前区间完全由上一交易日（T-1）的数据推算
        df = df[df["date"] < cutoff_ts].reset_index(drop=True)
        if len(df) < 16:
            raise ValueError(f"在 {target_trade_date} 之前可用历史日线不足 16 根，无法回放")
    else:
        target_day_ohlc = None

    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = float(tr.tail(14).mean())
    ma5 = float(c.tail(5).mean())
    ma20 = float(c.tail(20).mean())

    last_bar = df.iloc[-1]
    base_date = last_bar["date"].strftime("%Y-%m-%d")
    bh, bl, bc = float(last_bar["high"]), float(last_bar["low"]), float(last_bar["close"])

    # A股委托价格最小变动单位为 0.01 元，统一四舍五入至分位，确保回放与实盘条件单完全一致
    cdp = round((bh + bl + 2.0 * bc) / 4.0, 2)
    eff_range = 0.5 * (bh - bl) + 0.5 * atr14

    sell_1 = round(max(bc * 1.012, cdp + 0.50 * eff_range), 2)   # 第一高抛位（常规日内脉冲高点）
    sell_2 = round(max(bc * 1.025, cdp + 0.90 * eff_range), 2)   # 第二强压力高抛位（极端冲高点）
    buy_1 = round(min(bc * 0.988, cdp - 0.50 * eff_range), 2)    # 第一低吸位（常规早盘急跌洗盘点）
    buy_2 = round(min(bc * 0.975, cdp - 0.90 * eff_range), 2)    # 第二深水低吸位（强支撑急杀点）

    # 分时黄线 VWAP 偏离报警阈值：取日均 ATR 波幅的 42%，最低不小于 1.5%
    vwap_trigger_pct = max(1.5, round((atr14 / bc) * 100.0 * 0.42, 2))

    return {
        "quote": quote,
        "base_date": base_date,
        "base_close": bc,
        "atr14": atr14,
        "atr_pct": atr14 / bc * 100.0,
        "ma5": ma5,
        "ma20": ma20,
        "cdp": cdp,
        "sell_1": sell_1,
        "sell_2": sell_2,
        "buy_1": buy_1,
        "buy_2": buy_2,
        "vwap_trigger_pct": vwap_trigger_pct,
        "target_day_ohlc": target_day_ohlc,
    }


def print_t0_plan(grid: dict, total_shares: int) -> None:
    """打印可直接抄进券商 App【网格/到价条件单】的做 T 计划表。"""
    q = grid["quote"]
    bc = grid["base_close"]
    # 建议每次做 T 动用底仓的 30%~40%，向下取 100 股整手（至少 100 股）
    t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100

    trend_state = "🟢 多头占优（适合【先低吸后高抛 正T】为主，防卖飞）" if bc >= grid["ma20"] else "🟡 均线下弱势（适合【冲高先卖后买回 倒T】降成本，严禁加仓留过夜）"
    vwap_bias = (q["price"] - q["vwap"]) / q["vwap"] * 100.0 if q["vwap"] > 0 else 0.0

    print(f"\n================ ⚡ 日内做 T 定量作战卡：{q['name']} ({q['code']}) ================")
    print(f"  📌 实时状态：现价={q['price']:.2f} ({q['pct']:+.2f}%) | 今日分时黄线(VWAP)={q['vwap']:.2f} (偏离黄线 {vwap_bias:+.2f}%)")
    print(f"  📏 股性波幅：14日均波幅 ATR={grid['atr14']:.2f} 元 ({grid['atr_pct']:.1f}%/天) | MA5={grid['ma5']:.2f} | MA20={grid['ma20']:.2f}")
    print(f"  🧭 趋势定调：{trend_state}")
    print(f"  📦 仓位分配：底仓 {total_shares} 股 -> 建议单笔做 T 机动股数：【{t_shares} 股】（收盘前还原总股数）")

    print(f"\n---------------- 🎯 下一交易日盘前挂单参考网格 (基于 {grid['base_date']} 收盘 {bc:.2f} 测算) ----------------")
    print(f"  🔴 【第二重压高抛位 (极强脉冲)】：{grid['sell_2']:.2f} 元 ({(grid['sell_2']/bc-1)*100:+.2f}%) -> 若再冲高可再卖 {t_shares} 股")
    print(f"  🟠 【第一常规高抛位 (倒T先卖点)】：{grid['sell_1']:.2f} 元 ({(grid['sell_1']/bc-1)*100:+.2f}%) -> 急拉不封板卖 {t_shares} 股，回落分时黄线接回")
    print(f"  ⚪ 【日内多空中轴线 (CDP枢轴) 】：{grid['cdp']:.2f} 元 (分时回落平T接回/出局参考锚点)")
    print(f"  🟢 【第一常规低吸位 (正T先买点)】：{grid['buy_1']:.2f} 元 ({(grid['buy_1']/bc-1)*100:+.2f}%) -> 早盘急杀缩量企稳买 {t_shares} 股，反弹黄线卖底仓")
    print(f"  🔵 【第二深水低吸位 (强支撑位) 】：{grid['buy_2']:.2f} 元 ({(grid['buy_2']/bc-1)*100:+.2f}%) -> 恐慌深蹲极限低吸位")

    expected_gross = (grid["sell_1"] - grid["cdp"]) * t_shares
    fee_est = grid["sell_1"] * t_shares * 0.0007  # 估算印花税万五+双边佣金万二
    print(
        f"\n  💰 单次半程 T 预估净差价：约 {expected_gross - fee_est:.0f} 元 "
        f"（扣印花税+佣金约 {fee_est:.1f} 元；A股做T价差至少需 >0.8% 才划算，切勿为两三分钱频繁刷单）"
    )
    print(
        "  ⚠️ 两条做 T 保命铁律：\n"
        "     1. 【防卖飞】：若开盘半小时内放倍量直线拉升 >7% 且所属板块掀涨停潮，撤掉高抛单防卖飞涨停；\n"
        "     2. 【不过夜】：正 T 低吸买进的那笔机动仓，无论赚亏必须在下午 14:50 前把底仓卖掉同等股数，绝不把做 T 变成被动重仓死扛！"
    )


def fetch_5day_intraday_minutes(full_symbol: str) -> dict[str, list[dict]]:
    """
    从腾讯免限流 5 日分时接口拉取最近 5 个交易日的 1 分钟级分时序列，并逐分钟还原真实分时黄线（VWAP）。

    输入:
      full_symbol: 带 sh/sz/bj 前缀的证券代码。
    输出:
      以 'YYYY-MM-DD' 为键、当日 09:30~15:00 分钟字典列表为值的映射（已剔除创业板/科创板 15:05 后的盘后定价交易）。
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
            # 创业板(300/301)与科创板(688)在 15:00 后有盘后固定价格交易，需剔除以避免污染连续竞价收盘数据
            if hhmm < "0930" or hhmm > "1500":
                continue
            parsed_tmp.append((hhmm, float(parts[1]), float(parts[2]), float(parts[3])))

        if not parsed_tmp:
            continue

        # 根据全日最高最低价区间自动校准成交量手数系数（股票 100 股/手、转债 10 张/手），保证每分钟 VWAP 与软件黄线一致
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

        # 5 日接口默认按日期倒序返回，统一保证分钟时间正序
        bars.sort(key=lambda x: x["hhmm"])
        result[iso_date] = bars

    return dict(sorted(result.items()))


def calc_a_share_t0_fee(sell_px: float, buy_px: float, shares: int, is_etf_or_bond: bool = False) -> float:
    """
    计算 A 股单次做 T 闭环的真实交易摩擦成本（卖出印花税万五 + 买卖双边佣金万 1.5，单边最低 5 元）。
    ETF 与可转债免收印花税且不少券商免最低 5 元限制，此处分开处理以贴近实盘账单。
    """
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
    用目标交易日之前（T-1）的数据算出盘前做 T 区间，再在目标日（T）真实的 1 分钟分时序列上逐分钟回放验效。

    同时检验两种执行方式：
      A. 静态网格挂单：盘前直接挂 sell_1 高抛单与 buy_1 低吸单，触价成交后等回到 CDP 中轴（或分时黄线）平仓；
         若直到 14:50 仍未回到目标平仓位，则按 14:50 分时价强制还原股数（严守做 T 不过夜铁律）。
      B. 动态分时黄线（VWAP）乖离盯盘：避开 09:30~09:34 开盘竞价噪音，09:35~14:30 间一旦偏离分时黄线超过阈值（或触及网格），
         执行先卖/先买，随后回到分时黄线（|乖离| <= 0.10%）或 14:50 收盘前平仓闭环。
    """
    grid = calc_cdp_atr_grid(full_symbol, target_trade_date=target_date)
    q = grid["quote"]
    bc = grid["base_close"]
    t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100
    is_etf_or_bond = full_symbol.startswith(("sh5", "sz15", "sh11", "sz12"))

    open_bar = bars[0]
    close_bar = bars[-1]
    high_bar = max(bars, key=lambda b: b["price"])
    low_bar = min(bars, key=lambda b: b["price"])
    day_ohlc = grid.get("target_day_ohlc")
    true_high = max(high_bar["price"], day_ohlc["high"]) if day_ohlc else high_bar["price"]
    true_low = min(low_bar["price"], day_ohlc["low"]) if day_ohlc else low_bar["price"]

    # 统计 09:35 之后分时稳定期的最大正/负黄线乖离极值，帮助用户直观看到当天脉冲幅度
    stable_bars = [b for b in bars if "0935" <= b["hhmm"] <= "1455"] or bars
    max_pos_bias_bar = max(stable_bars, key=lambda b: b["bias_pct"])
    max_neg_bias_bar = min(stable_bars, key=lambda b: b["bias_pct"])
    force_exit_bar = next((b for b in bars if b["hhmm"] >= "1450"), close_bar)

    # 判定当天全天波动落在昨天算出的哪个网格区间（结合真实日线盘口极值判定）
    zones_touched = []
    if true_high >= grid["sell_2"]:
        zones_touched.append("刺破【第二重压高抛位】")
    elif true_high >= grid["sell_1"]:
        zones_touched.append("触及【第一常规高抛位】")
    elif true_high >= grid["cdp"]:
        zones_touched.append("上方运行于【CDP中轴 ~ 第一高抛位】之间")
    else:
        zones_touched.append("全天受压于【CDP中轴】下方")

    if true_low <= grid["buy_2"]:
        zones_touched.append("下探刺破【第二深水低吸位】")
    elif true_low <= grid["buy_1"]:
        zones_touched.append("下探触及【第一常规低吸位】")
    elif true_low <= grid["cdp"]:
        zones_touched.append("下方回踩穿破【CDP中轴】")
    else:
        zones_touched.append("下方未跌破【CDP中轴】")

    # ---------------- 策略 A：盘前静态网格条件单回放 ----------------
    static_trade = None
    for idx, b in enumerate(bars):
        if b["hhmm"] > "1430":
            break
        if b["price"] >= grid["sell_1"]:
            # 触及第一高抛位：按挂单价 sell_1 卖出（若开盘直接跳空高开在 sell_1 之上则按开盘价成交）
            entry_px = open_bar["price"] if idx == 0 and open_bar["price"] > grid["sell_1"] else grid["sell_1"]
            exit_bar = force_exit_bar
            exit_px = force_exit_bar["price"]
            exit_reason = "14:50 收盘前纪律买回还原"
            # 倒 T 止盈条件：不仅要回到分时黄线或 CDP 中轴，还必须比卖出价至少低 0.8%（覆盖税费并锁住净利），避免黄线上移导致高买亏损止盈
            min_buyback_cap = entry_px * 0.992
            for fb in bars[idx + 1:]:
                if fb["hhmm"] > "1450":
                    break
                if fb["price"] <= min_buyback_cap and (fb["price"] <= grid["cdp"] or fb["price"] <= fb["vwap"]):
                    exit_bar = fb
                    exit_px = fb["price"]
                    exit_reason = f"回落至分时黄线({fb['vwap']:.2f})/CDP中轴止盈接回"
                    break
            fee = calc_a_share_t0_fee(entry_px, exit_px, t_shares, is_etf_or_bond)
            gross = (entry_px - exit_px) * t_shares
            static_trade = {
                "mode": "倒T（先高抛后接回）",
                "entry_time": b["time"],
                "entry_px": entry_px,
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_reason,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break
        # 正 T 低吸严守“早盘急跌可接、午后单边跳水不接飞刀”纪律（仅限 13:00 前开正 T）
        if b["hhmm"] <= "1300" and b["price"] <= grid["buy_1"]:
            entry_px = open_bar["price"] if idx == 0 and open_bar["price"] < grid["buy_1"] else grid["buy_1"]
            exit_bar = force_exit_bar
            exit_px = force_exit_bar["price"]
            exit_reason = "14:50 收盘前纪律卖出还原（不过夜）"
            min_sell_cap = entry_px * 1.008
            for fb in bars[idx + 1:]:
                if fb["hhmm"] > "1450":
                    break
                if fb["price"] >= min_sell_cap and (fb["price"] >= grid["cdp"] or fb["price"] >= fb["vwap"]):
                    exit_bar = fb
                    exit_px = fb["price"]
                    exit_reason = f"反弹至分时黄线({fb['vwap']:.2f})/CDP中轴止盈高抛"
                    break
            fee = calc_a_share_t0_fee(exit_px, entry_px, t_shares, is_etf_or_bond)
            gross = (exit_px - entry_px) * t_shares
            static_trade = {
                "mode": "正T（早盘先低吸后高抛）",
                "entry_time": b["time"],
                "entry_px": entry_px,
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_reason,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break

    # ---------------- 策略 B：盘中分时黄线（VWAP）乖离盯盘回放 ----------------
    vwap_trade = None
    trig = grid["vwap_trigger_pct"]
    for idx, b in enumerate(bars):
        # 跳过开盘前 5 分钟，避免第一笔集合竞价后分时黄线与现价重合或剧烈跳动产生假信号
        if b["hhmm"] < "0935" or b["hhmm"] > "1430":
            continue
        if b["bias_pct"] >= trig or b["price"] >= grid["sell_1"]:
            entry_px = b["price"]
            exit_bar = force_exit_bar
            exit_px = force_exit_bar["price"]
            exit_reason = "14:50 收盘前纪律买回还原"
            min_buyback_cap = entry_px * 0.992
            for fb in bars[idx + 1:]:
                if fb["hhmm"] > "1450":
                    break
                # 价格回落贴近分时黄线（乖离 <= 0.10%）或跌回 CDP 中轴，且保证至少 0.8% 正向价差时落袋接回
                if fb["price"] <= min_buyback_cap and (fb["bias_pct"] <= 0.10 or fb["price"] <= grid["cdp"]):
                    exit_bar = fb
                    exit_px = fb["price"]
                    exit_reason = f"回踩分时黄线({fb['vwap']:.2f})/CDP中轴({grid['cdp']:.2f})止盈接回"
                    break
            fee = calc_a_share_t0_fee(entry_px, exit_px, t_shares, is_etf_or_bond)
            gross = (entry_px - exit_px) * t_shares
            vwap_trade = {
                "mode": "倒T（脉冲偏离黄线高抛 -> 回踩黄线买回）",
                "entry_time": b["time"],
                "entry_px": entry_px,
                "entry_vwap": b["vwap"],
                "entry_bias": b["bias_pct"],
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_reason,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break
        if b["hhmm"] <= "1300" and (b["bias_pct"] <= -trig or b["price"] <= grid["buy_1"]):
            entry_px = b["price"]
            exit_bar = force_exit_bar
            exit_px = force_exit_bar["price"]
            exit_reason = "14:50 收盘前纪律卖出还原（不过夜）"
            min_sell_cap = entry_px * 1.008
            for fb in bars[idx + 1:]:
                if fb["hhmm"] > "1450":
                    break
                if fb["price"] >= min_sell_cap and (fb["bias_pct"] >= -0.10 or fb["price"] >= grid["cdp"]):
                    exit_bar = fb
                    exit_px = fb["price"]
                    exit_reason = f"反抽分时黄线({fb['vwap']:.2f})/CDP中轴({grid['cdp']:.2f})止盈卖出"
                    break
            fee = calc_a_share_t0_fee(exit_px, entry_px, t_shares, is_etf_or_bond)
            gross = (exit_px - entry_px) * t_shares
            vwap_trade = {
                "mode": "正T（早盘急跌偏离黄线低吸 -> 反抽黄线卖出）",
                "entry_time": b["time"],
                "entry_px": entry_px,
                "entry_vwap": b["vwap"],
                "entry_bias": b["bias_pct"],
                "exit_time": exit_bar["time"],
                "exit_px": exit_px,
                "exit_reason": exit_reason,
                "gross": gross,
                "fee": fee,
                "net": gross - fee,
            }
            break

    if verbose:
        print(
            f"\n================ 🧪 日内做 T 历史实盘回放：{q['name']} ({q['code']}) | 验证日: {target_date} ================"
        )
        print(
            f"  📅 盘前基准（严格截取上一交易日 {grid['base_date']} 盘后数据，零未来函数）：\n"
            f"     昨收={bc:.2f} 元 | 14日均波幅 ATR={grid['atr14']:.2f} 元 ({grid['atr_pct']:.2f}%) | "
            f"分时黄线报警阈值=±{trig:.2f}%"
        )
        print(
            f"  🎯 {grid['base_date']} 盘后推算出的 {target_date} 做 T 区间：\n"
            f"     🔴 第二重压高抛位: {grid['sell_2']:.2f} ({(grid['sell_2']/bc-1)*100:+.2f}%)\n"
            f"     🟠 第一常规高抛位: {grid['sell_1']:.2f} ({(grid['sell_1']/bc-1)*100:+.2f}%)\n"
            f"     ⚪ 日内多空中轴线: {grid['cdp']:.2f} ({(grid['cdp']/bc-1)*100:+.2f}%)  <-- 回落平T锚点\n"
            f"     🟢 第一常规低吸位: {grid['buy_1']:.2f} ({(grid['buy_1']/bc-1)*100:+.2f}%)\n"
            f"     🔵 第二深水低吸位: {grid['buy_2']:.2f} ({(grid['buy_2']/bc-1)*100:+.2f}%)"
        )
        tick_note = (
            f"（日线逐笔最高 {true_high:.2f} / 最低 {true_low:.2f}）"
            if day_ohlc and (abs(true_high - high_bar["price"]) > 0.01 or abs(true_low - low_bar["price"]) > 0.01)
            else ""
        )
        print(
            f"\n  📈 {target_date} 真实 1 分钟分时走势复盘（共 {len(bars)} 根分钟线）{tick_note}：\n"
            f"     开盘={open_bar['price']:.2f} ({(open_bar['price']/bc-1)*100:+.2f}%) | "
            f"分钟收盘最高={high_bar['price']:.2f} (@{high_bar['time']}, {(high_bar['price']/bc-1)*100:+.2f}%) | "
            f"分钟收盘最低={low_bar['price']:.2f} (@{low_bar['time']}, {(low_bar['price']/bc-1)*100:+.2f}%) | "
            f"收盘={close_bar['price']:.2f} ({(close_bar['price']/bc-1)*100:+.2f}%)\n"
            f"     全天最终分时黄线(VWAP)={close_bar['vwap']:.2f} 元 | 实际运行区间：{'，且'.join(zones_touched)}\n"
            f"     盘中最大向上偏离黄线：{max_pos_bias_bar['time']} 现价 {max_pos_bias_bar['price']:.2f} vs 当时黄线 {max_pos_bias_bar['vwap']:.2f} "
            f"(乖离 {max_pos_bias_bar['bias_pct']:+.2f}%)\n"
            f"     盘中最大向下偏离黄线：{max_neg_bias_bar['time']} 现价 {max_neg_bias_bar['price']:.2f} vs 当时黄线 {max_neg_bias_bar['vwap']:.2f} "
            f"(乖离 {max_neg_bias_bar['bias_pct']:+.2f}%)"
        )

        print(f"\n  ---------------- 🅰️ 方式一：【盘前静态网格条件单】（底仓 {total_shares} 股，机动 {t_shares} 股） ----------------")
        if static_trade is not None:
            st = static_trade
            print(
                f"     ✅ 触发成交！类型：{st['mode']}\n"
                f"     - 开仓：{st['entry_time']} @ {st['entry_px']:.2f} 元 ({t_shares} 股)\n"
                f"     - 平仓：{st['exit_time']} @ {st['exit_px']:.2f} 元（{st['exit_reason']}）\n"
                f"     - 账单：毛差价 {st['gross']:+.1f} 元 - 印花税与双边佣金 {st['fee']:.1f} 元 = "
                f"【净赚 {st['net']:+.1f} 元】（将 {total_shares} 股持仓成本降低 {st['net']/total_shares:+.3f} 元/股）"
            )
        else:
            diff_sell1 = grid["sell_1"] - true_high
            diff_buy1 = true_low - grid["buy_1"]
            print(
                f"     ⏸️ 未触发成交（全天在网格内部震荡，空手观望 0 磨损）：\n"
                f"     - 日内盘口最高冲至 {true_high:.2f}（分钟收盘 {high_bar['price']:.2f} @{high_bar['time']}），距第一高抛位 {grid['sell_1']:.2f} 还差 {diff_sell1:.2f} 元 ({diff_sell1/bc*100:.2f}%)；\n"
                f"     - 日内盘口最低回踩 {true_low:.2f}（分钟收盘 {low_bar['price']:.2f} @{low_bar['time']}），距第一低吸位 {grid['buy_1']:.2f} 还差 {diff_buy1:.2f} 元 ({diff_buy1/bc*100:.2f}%）。"
            )

        print(f"\n  ---------------- 🅱️ 方式二：【盘中分时黄线 VWAP 乖离盯盘】（阈值 ±{trig:.2f}%） ----------------")
        if vwap_trade is not None:
            vt = vwap_trade
            print(
                f"     ✅ 触发报警并成交！类型：{vt['mode']}\n"
                f"     - 触发：{vt['entry_time']} 现价 {vt['entry_px']:.2f} 元（当时分时黄线 {vt['entry_vwap']:.2f}，乖离 {vt['entry_bias']:+.2f}%）\n"
                f"     - 平仓：{vt['exit_time']} @ {vt['exit_px']:.2f} 元（{vt['exit_reason']}）\n"
                f"     - 账单：毛差价 {vt['gross']:+.1f} 元 - 印花税与双边佣金 {vt['fee']:.1f} 元 = "
                f"【净赚 {vt['net']:+.1f} 元】（将 {total_shares} 股持仓成本降低 {vt['net']/total_shares:+.3f} 元/股）"
            )
        else:
            print(
                f"     ⏸️ 未触发分时极端偏离报警（全天围绕黄线窄幅波动，最大正乖离 {max_pos_bias_bar['bias_pct']:+.2f}% / "
                f"最大负乖离 {max_neg_bias_bar['bias_pct']:+.2f}%，均未达 ±{trig:.2f}% 阈值，避免无效刷单送手续费）。"
            )

    return {
        "date": target_date,
        "base_date": grid["base_date"],
        "base_close": bc,
        "high": high_bar["price"],
        "low": low_bar["price"],
        "close": close_bar["price"],
        "sell_1": grid["sell_1"],
        "cdp": grid["cdp"],
        "buy_1": grid["buy_1"],
        "static_net": static_trade["net"] if static_trade else 0.0,
        "static_triggered": static_trade is not None,
        "vwap_net": vwap_trade["net"] if vwap_trade else 0.0,
        "vwap_triggered": vwap_trade is not None,
    }


def run_replay_mode(full_symbol: str, replay_arg: str, total_shares: int) -> None:
    """
    执行单日或近 5 个交易日连续分时做 T 回放，输出真实触发率与扣费净收益汇总。
    """
    five_days = fetch_5day_intraday_minutes(full_symbol)
    available_dates = list(five_days.keys())
    arg_clean = replay_arg.strip().lower()

    if arg_clean in ("5d", "all", "5"):
        print(f"\n📊 正在连续回放最近 {len(available_dates)} 个交易日 ({available_dates[0]} ~ {available_dates[-1]}) 的每分钟真实做 T 效果...")
        records = [
            simulate_single_day_t0(full_symbol, dt, five_days[dt], total_shares, verbose=True)
            for dt in available_dates
        ]
        s_cnt = sum(1 for r in records if r["static_triggered"])
        v_cnt = sum(1 for r in records if r["vwap_triggered"])
        s_sum = sum(r["static_net"] for r in records)
        v_sum = sum(r["vwap_net"] for r in records)
        print(
            f"\n================ 🏁 近 {len(records)} 个交易日做 T 实测成绩单（底仓 {total_shares} 股） ================\n"
            f"  🅰️ 静态盘前网格挂单：触发 {s_cnt}/{len(records)} 天 | 累计扣税费净收益：【{s_sum:+.1f} 元】（每股降本 {s_sum/total_shares:+.3f} 元）\n"
            f"  🅱️ 动态分时黄线盯盘：触发 {v_cnt}/{len(records)} 天 | 累计扣税费净收益：【{v_sum:+.1f} 元】（每股降本 {v_sum/total_shares:+.3f} 元）"
        )
        return

    if arg_clean in ("today", "latest", ""):
        target_dt = available_dates[-1]
    else:
        norm = arg_clean.replace("/", "-")
        if len(norm) == 8 and norm.isdigit():
            norm = f"{norm[:4]}-{norm[4:6]}-{norm[6:8]}"
        if norm not in five_days:
            raise ValueError(
                f"免费 1 分钟分时接口仅保留最近 5 个交易日 {available_dates}，不支持回放 {norm}"
            )
        target_dt = norm

    simulate_single_day_t0(full_symbol, target_dt, five_days[target_dt], total_shares, verbose=True)


def watch_intraday_vwap(full_symbol: str, grid: dict, interval_sec: int, push_feishu: bool) -> None:
    """
    盘中实时盯盘循环：监控现价与分时黄线（VWAP）及预设高抛低吸位的实时碰撞，触发时打印并可选推送飞书。
    """
    trigger_pct = grid["vwap_trigger_pct"]
    notifier = None
    if push_feishu:
        from core.config import Settings
        from core.notify.feishu import FeishuNotifier

        notifier = FeishuNotifier(Settings.from_env())

    print(
        f"\n👀 已启动盘中分时盯盘模式（每 {interval_sec} 秒刷新 | 分时黄线偏离报警阈值: ±{trigger_pct:.2f}%，按 Ctrl+C 停止）..."
    )
    last_alert_tag = ""

    while True:
        try:
            q = fetch_realtime_quote_and_vwap(full_symbol)
            px, vwap = q["price"], q["vwap"]
            bias_vwap = (px - vwap) / vwap * 100.0 if vwap > 0 else 0.0
            now_t = datetime.now().strftime("%H:%M:%S")

            alert_msg = ""
            alert_tag = ""
            if px >= grid["sell_2"] or bias_vwap >= trigger_pct * 1.35:
                alert_tag = "SELL_2"
                alert_msg = f"🔴【极强高抛T信号】{q['name']} 现价 {px:.2f} ({q['pct']:+.2f}%)，大幅高出分时黄线({vwap:.2f}) {bias_vwap:+.2f}%！"
            elif px >= grid["sell_1"] or bias_vwap >= trigger_pct:
                alert_tag = "SELL_1"
                alert_msg = f"🟠【常规高抛T信号】{q['name']} 现价 {px:.2f} ({q['pct']:+.2f}%)，触及高抛区/偏离分时黄线({vwap:.2f}) {bias_vwap:+.2f}%。"
            elif px <= grid["buy_2"] or bias_vwap <= -trigger_pct * 1.35:
                alert_tag = "BUY_2"
                alert_msg = f"🔵【深水低吸T信号】{q['name']} 现价 {px:.2f} ({q['pct']:+.2f}%)，急杀低于分时黄线({vwap:.2f}) {bias_vwap:+.2f}%！"
            elif px <= grid["buy_1"] or bias_vwap <= -trigger_pct:
                alert_tag = "BUY_1"
                alert_msg = f"🟢【常规低吸T信号】{q['name']} 现价 {px:.2f} ({q['pct']:+.2f}%)，回踩低吸区/低于分时黄线({vwap:.2f}) {bias_vwap:+.2f}%。"

            print(
                f"  [{now_t}] {q['name']} 现价={px:.2f} ({q['pct']:+.2f}%) | 分时黄线VWAP={vwap:.2f} | "
                f"偏离黄线={bias_vwap:+.2f}% | 成交={q['amount_yi']:.2f}亿"
            )

            # 同一档位信号不重复刷屏，档位变化时才二次报警推送
            if alert_msg and alert_tag != last_alert_tag:
                last_alert_tag = alert_tag
                print(f"\n  🔔 {alert_msg}\n")
                if notifier is not None:
                    notifier.send_text(f"{alert_msg}\n时间：{now_t}\n参考中轴回补位：{vwap:.2f} 元")
            elif not alert_msg and abs(bias_vwap) < trigger_pct * 0.5:
                # 价格回归分时黄线附近后重置报警锁，允许下午再次触发新一轮做 T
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
    parser = argparse.ArgumentParser(description="A股持仓日内做T高低点定量测算与盘中分时盯盘助手")
    parser.add_argument("symbol", help="6位股票/ETF/可转债代码（例如 301536）")
    parser.add_argument("--shares", type=int, default=1000, help="你当前持有的底仓股数（默认 1000 股）")
    parser.add_argument("--watch", action="store_true", help="开启盘中实时分时黄线(VWAP)乖离率盯盘报警")
    parser.add_argument("--interval", type=int, default=20, help="盯盘刷新间隔秒数（默认 20 秒）")
    parser.add_argument("--feishu", action="store_true", help="盘中触发高抛/低吸信号时同步推送到飞书")
    parser.add_argument(
        "--replay",
        nargs="?",
        const="today",
        default=None,
        help="回放验效模式：默认回放最新交易日（用前一日数据算区间并在今日1分钟分时上检验），也可传 '5d' 连测近5天或指定日期",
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
