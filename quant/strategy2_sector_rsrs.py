#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略 ②：A 股 10 大行业 ETF 风口轮动 + RSRS 大盘择时策略（独立调试版）。

与「策略 ① 四大跨国资产轮动」的核心区别：
  1. 资产池不同：① 是跨国低相关大类资产（A股+美股+黄金）；本策略全部是纯 A 股内部的 10 个高弹性细分行业；
  2. 择时风控引擎不同：① 只看第一名涨幅是否 >0；本策略引入券商金工经典的 RSRS（阻力支撑相对强度）给沪深300大盘测温；
  3. 分散度与防过热：行业波动剧烈，默认分仓买前 2 名（TOP_N=2），并提供 MAX_OVERHEAT_RET 防追高开关。

调试建议：
  1. 试试开启防电风扇追高阈值：把 MAX_OVERHEAT_RET 从 None 改成 0.18（20日已暴涨超18%的行业不追高接盘）；
  2. 调整 REBALANCE_DAYS（如 3 日 / 5 日周频 / 10 日双周）与 MOM_WINDOW（如 10 / 15 / 20 日）；
  3. 调整 RSRS_SELL_THRESHOLD（如 -0.7 改 -0.3 更早空仓避险，或改 -1.0 更迟钝）。
"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import akquant as aq
from akquant import Strategy
import akshare as ak
import numpy as np
import pandas as pd

try:
    from report_cn import print_metrics_cn
except ImportError:
    from quant.report_cn import print_metrics_cn

logging.getLogger("akquant").setLevel(logging.WARNING)

# ==================== 🔧 核心可调参数区（直接改这里做实验） ====================

START_DATE = "20220101"
INITIAL_CASH = 100_000.0
COMMISSION_RATE = 0.0001          # ETF 佣金率（万一，免印花税）
FORCE_REFRESH_DATA = False        # 设为 True 时强制重新联网拉取最新行情

# 大盘择时基准（仅用于计算 RSRS 大盘温度，不作为行业买入对象）
BENCHMARK_CODE = "510300"
BENCHMARK_FULL = "sh510300"

# A 股 10 大核心高弹性行业 ETF 候选池
SECTOR_10_POOL: dict[str, tuple[str, str]] = {
    "512480": ("sh512480", "半导体ETF"),
    "515980": ("sh515980", "人工智能ETF"),
    "515790": ("sh515790", "光伏ETF"),
    "512880": ("sh512880", "证券ETF"),
    "512010": ("sh512010", "医药ETF"),
    "512660": ("sh512660", "军工ETF"),
    "512400": ("sh512400", "有色金属ETF"),
    "159928": ("sz159928", "消费ETF"),
    "512800": ("sh512800", "银行ETF"),
    "515220": ("sh515220", "煤炭ETF"),
}

MOM_WINDOW = 20                   # 行业强弱动量回看天数
REBALANCE_DAYS = 5                # 行业换仓检查周期（默认每 5 个交易日即每周调仓 1 次，减少电风扇摩擦）
TOP_N = 2                         # 每次持有排名前几的行业 ETF（默认前 2 名各半仓）

# RSRS（阻力支撑相对强度）大盘择时参数
RSRS_N = 18                       # 计算最高价与最低价回归斜率 beta 的窗口天数
RSRS_M = 120                      # 计算斜率标准分 Z-Score 的历史样本长度
RSRS_SELL_THRESHOLD = -0.7        # RSRS 修正标准分低于此阈值时判定大盘支撑破位，强制一键空仓

# 💡 防 A 股“电风扇追高接盘”过滤：近 MOM_WINDOW 日涨幅超过该值视为情绪过热跳过（None 表示不限制，可试改 0.18）
MAX_OVERHEAT_RET: float | None = None

# ==============================================================================

CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_qfq_daily(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载单个标的的前复权日线，默认优先读取本地缓存以实现秒级调参。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{full_symbol}_{start_date}_{end_date}.csv"
    if cache_file.is_file() and not FORCE_REFRESH_DATA:
        df = pd.read_csv(cache_file)
        df["date"] = pd.to_datetime(df["date"])
        return df

    df = ak.stock_zh_a_hist_tx(
        symbol=full_symbol,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)
    df.to_csv(cache_file, index=False)
    return df


def compute_rsrs_series(highs: np.ndarray, lows: np.ndarray, n: int = 18, m: int = 120) -> tuple[float, float]:
    """
    根据最高价与最低价序列计算最新的 RSRS 斜率 beta 及 R² 修正标准分。
    原理：每日最高价代表多头突破阻力意愿，最低价代表空头试探支撑底线；
    用近 n 日 High 对 Low 回归求斜率 beta，斜率越陡说明多头力量越强于空头支撑。
    输出：(当前斜率 beta, 修正标准分 rsrs_score)。
    """
    if len(highs) < n + 30:
        return 1.0, 0.0

    start_idx = max(n, len(highs) - m)
    betas: list[float] = []
    last_r2 = 0.0

    for end_i in range(start_idx, len(highs) + 1):
        x = lows[end_i - n : end_i].astype(float)
        y = highs[end_i - n : end_i].astype(float)
        x_std = float(np.std(x))
        y_std = float(np.std(y))
        if x_std <= 1e-9 or y_std <= 1e-9:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        betas.append(corr * (y_std / x_std))
        last_r2 = corr * corr

    if len(betas) < 20:
        return 1.0, 0.0

    arr = np.array(betas, dtype=float)
    std = float(np.std(arr))
    curr_beta = float(arr[-1])
    if std <= 1e-9:
        return curr_beta, 0.0

    z_score = (curr_beta - float(np.mean(arr))) / std
    return curr_beta, z_score * last_r2


class SectorRsrsRotationStrategy(Strategy):
    """RSRS 大盘温度择时 + A 股 10 大行业 ETF 强弱轮动策略。"""

    def on_start(self) -> None:
        """初始化历史缓冲区深度并订阅大盘基准与 10 大行业 ETF。"""
        self.req_len = max(RSRS_M + RSRS_N + 5, MOM_WINDOW + 5)
        self.set_history_depth(self.req_len + 5)
        self.days_seen = 0
        self.sector_symbols = list(SECTOR_10_POOL.keys())
        self.subscribe(BENCHMARK_CODE)
        for s in self.sector_symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        """每日检查大盘 RSRS 破位风控；到达调仓周期日时更新 TopN 强势行业持仓。"""
        self.days_seen += 1
        if self.days_seen <= MOM_WINDOW + 10:
            return

        bm_len = min(self.days_seen - 1, self.req_len)
        bm_highs = self.get_history(count=bm_len, symbol=BENCHMARK_CODE, field="high")
        bm_lows = self.get_history(count=bm_len, symbol=BENCHMARK_CODE, field="low")
        valid_mask = ~(np.isnan(bm_highs) | np.isnan(bm_lows))
        _, rsrs_score = compute_rsrs_series(bm_highs[valid_mask], bm_lows[valid_mask], RSRS_N, RSRS_M)

        # 大盘支撑破位时不论是否到调仓日，立即触发一键清仓保护
        if rsrs_score < RSRS_SELL_THRESHOLD:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        if self.days_seen % REBALANCE_DAYS != 0:
            return

        h_map = self.get_history_map(count=MOM_WINDOW, symbols=self.sector_symbols, field="close")
        scores: dict[str, float] = {}
        for sym, closes in h_map.items():
            if np.isnan(closes).any() or float(closes[0]) <= 0:
                continue
            ret = (float(closes[-1]) - float(closes[0])) / float(closes[0])
            # 过滤下跌行业，以及（若开启）短期暴涨过热容易回调的行业
            if ret <= 0:
                continue
            if MAX_OVERHEAT_RET is not None and ret > MAX_OVERHEAT_RET:
                continue
            scores[sym] = ret

        picked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:TOP_N]
        if not picked:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        weight = 0.95 / len(picked)
        self.rebalance_weights(
            target_weights={sym: weight for sym, _ in picked},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.03,
        )


def print_live_sector_diagnostics(data_map: dict[str, pd.DataFrame]) -> None:
    """打印最新交易日的沪深300 RSRS 大盘温度与 10 大行业动量排行榜。"""
    bm_df = data_map[BENCHMARK_CODE]
    last_dt = bm_df["date"].iloc[-1].strftime("%Y-%m-%d")
    beta, rsrs_score = compute_rsrs_series(
        bm_df["high"].to_numpy(dtype=float),
        bm_df["low"].to_numpy(dtype=float),
        RSRS_N,
        RSRS_M,
    )

    market_ok = rsrs_score >= RSRS_SELL_THRESHOLD
    thermometer = "🟢 安全可做多" if market_ok else "🔴 支撑破位（触发大盘空仓线）"

    print(f"\n================ 策略 ② 今日 RSRS 大盘温度与 10 大行业排行 (截至 {last_dt}) ================")
    print(
        f"  🌡️ 沪深300 RSRS 斜率={beta:.3f} | RSRS修正标准分={rsrs_score:+.2f} "
        f"(空仓阈值 {RSRS_SELL_THRESHOLD:+.2f}) -> {thermometer}\n"
    )

    ranking: list[tuple[str, str, float]] = []
    for code, (_, name) in SECTOR_10_POOL.items():
        df = data_map[code]
        if len(df) >= MOM_WINDOW:
            c0 = float(df["close"].iloc[-MOM_WINDOW])
            c1 = float(df["close"].iloc[-1])
            ranking.append((code, name, (c1 - c0) / c0))

    ranking.sort(key=lambda x: x[2], reverse=True)
    selected: list[str] = []
    for idx, (code, name, ret) in enumerate(ranking, 1):
        overheated = MAX_OVERHEAT_RET is not None and ret > MAX_OVERHEAT_RET
        tag = ""
        if market_ok and ret > 0 and not overheated and len(selected) < TOP_N:
            selected.append(f"{name}({code})")
            tag = " ⭐ [入选风口]"
        elif overheated:
            tag = " 🔥 [短期过热跳过]"
        elif ret <= 0:
            tag = " ❄️ [下跌趋势剔除]"
        print(f"  {idx:>2}. {name:<8} ({code}) | 近 {MOM_WINDOW} 日涨幅: {ret * 100:+.2f}%{tag}")

    if not market_ok:
        print("\n🛡️ 当前信号：【全部空仓避险】（大盘 RSRS 处于破位危险区）")
    elif selected:
        print(f"\n👉 当前信号：【分仓持有 ({len(selected)} 只)：{' + '.join(selected)}】")
    else:
        print("\n🛡️ 当前信号：【全部空仓避险】（10 大行业近 20 日均无有效上涨主线）")


def main() -> None:
    """运行策略 ② 独立回测并输出中文成绩单与今日 10 大行业风口诊断。"""
    end_date = datetime.now().strftime("%Y%m%d")
    data_map: dict[str, pd.DataFrame] = {
        BENCHMARK_CODE: load_qfq_daily(BENCHMARK_CODE, BENCHMARK_FULL, START_DATE, end_date)
    }
    for code, (full_sym, _) in SECTOR_10_POOL.items():
        data_map[code] = load_qfq_daily(code, full_sym, START_DATE, end_date)

    req_depth = max(RSRS_M + RSRS_N + 15, MOM_WINDOW + 15)
    all_symbols = [BENCHMARK_CODE] + list(SECTOR_10_POOL.keys())

    result = aq.run_backtest(
        data=data_map,
        strategy=SectorRsrsRotationStrategy,
        symbols=all_symbols,
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=req_depth,
    )

    print_metrics_cn(
        result,
        title=(
            f"策略 ② 10大行业ETF+RSRS择时成绩单 "
            f"(动量={MOM_WINDOW}日, 每{REBALANCE_DAYS}日调仓, Top{TOP_N}, 过热上限={MAX_OVERHEAT_RET})"
        ),
    )
    print_live_sector_diagnostics(data_map)


if __name__ == "__main__":
    main()
