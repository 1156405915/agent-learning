#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略 ⑤：海龟 20 日通道突破 + ATR 吊灯动态移动止盈策略（独立调试版）。

海龟突破 + ATR 移动止盈策略（自选股“买卖纪律”神器）
核心规则：
右侧买点：股价处于 60 日均线上方，且放量突破过去 20 日最高价 才进场（绝不在下跌途中接飞刀）；
移动止盈锁利（核心灵魂）：买入后记录持仓期间达到的最高价，只要从最高点回撤超过 2.5 倍 ATR（真实日均波动幅度） 就无条件卖出——股价越涨，止盈线自动跟着往上抬，既不会早早卖飞大牛股，也绝不会让煮熟的鸭子飞了。

适用场景：给高弹性板块 ETF 或自选强势股做“右侧突破追主升浪 + 铁血移动止盈保利润”。
调试建议：
  1. 调整 ATR_STOP_MULT（如 2.0 更灵敏锁利 vs 3.0 扛住更大洗盘吃长波段）；
  2. 调整 ENTRY_WINDOW（如 20 日突破 vs 30/55 日大级别海龟突破）；
  3. 可以把 TURTLE_POOL 替换成你自己平时关注的几只自选股票或行业 ETF 测试买卖纪律。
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
COMMISSION_RATE = 0.0001          # ETF 佣金万一（若测个股可改为 0.0005）
FORCE_REFRESH_DATA = False        # 设为 True 时强制重新联网拉取最新行情

# 海龟突破监控池：标的代码 -> (腾讯前复权代码, 中文名称)
TURTLE_POOL: dict[str, tuple[str, str]] = {
    "159915": ("sz159915", "创业板ETF"),
    "512480": ("sh512480", "半导体ETF"),
    "512880": ("sh512880", "证券ETF"),
    "518880": ("sh518880", "黄金ETF"),
}

ENTRY_WINDOW = 20                 # 唐奇安突破买入窗口：突破过去 20 日最高价进场
EXIT_WINDOW = 10                  # 唐奇安通道跌破窗口：跌破过去 10 日最低价离场
TREND_MA_WINDOW = 60              # 中期趋势过滤均线：收盘价需在 60 日均线上方才开仓
ATR_WINDOW = 14                   # ATR（平均真实波幅）计算周期
ATR_STOP_MULT = 2.5               # 吊灯移动止盈倍数：从持仓最高点回撤 2.5 * ATR 立即清仓
MAX_POSITIONS = 2                 # 最多同时持有几只突破标的（分散单一假突破风险）

# ==============================================================================

CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_qfq_daily(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载单个标的的前复权日线，默认优先读取本地缓存。"""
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


def calc_atr_array(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    """计算最近 period 个交易日的平均真实波动幅度 (ATR)。"""
    h = highs[-(period + 1):]
    l = lows[-(period + 1):]
    c = closes[-(period + 1):]
    trs = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )
    return float(np.mean(trs))


class TurtleAtrTrailingStrategy(Strategy):
    """海龟通道突破进场 + 吊灯 ATR 动态移动止盈离场。"""

    def on_start(self) -> None:
        """初始化历史缓冲区并订阅监控池。"""
        self.req_len = max(TREND_MA_WINDOW, ENTRY_WINDOW + 2, EXIT_WINDOW + 2, ATR_WINDOW + 2) + 5
        self.set_history_depth(self.req_len + 5)
        self.days_seen = 0
        self.symbols = list(TURTLE_POOL.keys())
        self.peaks: dict[str, float] = {}  # 已持仓标的 -> 建仓以来最高收盘价
        for s in self.symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        """每日盘前检查突破进场信号与移动止损离场线。"""
        self.days_seen += 1
        if self.days_seen <= self.req_len:
            return

        changed = False
        candidate_entries: list[tuple[str, float]] = []

        for sym in self.symbols:
            closes = self.get_history(count=self.req_len, symbol=sym, field="close")
            highs = self.get_history(count=self.req_len, symbol=sym, field="high")
            lows = self.get_history(count=self.req_len, symbol=sym, field="low")
            if np.isnan(closes).any() or np.isnan(highs).any() or np.isnan(lows).any():
                continue

            price = float(closes[-1])
            ma_trend = float(np.mean(closes[-TREND_MA_WINDOW:]))
            atr = calc_atr_array(highs, lows, closes, ATR_WINDOW)

            if sym in self.peaks:
                # 持仓中：刷新最高价，只要收盘价跌穿吊灯止盈线或 10 日低点立即平仓
                self.peaks[sym] = max(self.peaks[sym], price)
                prev_exit_low = float(np.min(lows[-(EXIT_WINDOW + 1):-1]))
                chandelier_stop = self.peaks[sym] - ATR_STOP_MULT * atr
                if price < chandelier_stop or price < prev_exit_low:
                    del self.peaks[sym]
                    changed = True
            else:
                # 空仓中：检查是否突破前 ENTRY_WINDOW 日最高价且位于趋势均线上方
                prev_entry_high = float(np.max(highs[-(ENTRY_WINDOW + 1):-1]))
                if price > prev_entry_high and price > ma_trend:
                    strength = (price - ma_trend) / ma_trend
                    candidate_entries.append((sym, strength))

        # 按趋势强度优先选入，直到填满 MAX_POSITIONS 个槽位
        candidate_entries.sort(key=lambda x: x[1], reverse=True)
        for sym, _ in candidate_entries:
            if len(self.peaks) >= MAX_POSITIONS:
                break
            closes = self.get_history(count=2, symbol=sym, field="close")
            self.peaks[sym] = float(closes[-1])
            changed = True

        if changed:
            if not self.peaks:
                self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            else:
                w = 0.95 / len(self.peaks)
                self.rebalance_weights(
                    target_weights={s: w for s in self.peaks},
                    liquidate_unmentioned=True,
                    rebalance_tolerance=0.02,
                )


def print_live_turtle_levels(data_map: dict[str, pd.DataFrame]) -> None:
    """打印最新交易日各标的的突破价位、ATR 波动值与动态止损参考线。"""
    print("\n================ 策略 ⑤ 今日海龟通道与 ATR 关键价位 ================")
    for code, df in data_map.items():
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        last_dt = df["date"].iloc[-1].strftime("%Y-%m-%d")

        price = float(closes[-1])
        ma_trend = float(np.mean(closes[-TREND_MA_WINDOW:]))
        prev_high = float(np.max(highs[-(ENTRY_WINDOW + 1):-1]))
        prev_low = float(np.min(lows[-(EXIT_WINDOW + 1):-1]))
        atr = calc_atr_array(highs, lows, closes, ATR_WINDOW)
        recent_peak = float(np.max(closes[-ENTRY_WINDOW:]))
        trailing_stop = max(prev_low, recent_peak - ATR_STOP_MULT * atr)

        if price > prev_high and price > ma_trend:
            status = "🚀 突破主升浪信号（满足右侧开仓条件）"
        elif price < trailing_stop:
            status = "🛡️ 跌破止盈/防守线（应空仓观望）"
        else:
            status = "⚪ 通道内运行（若已持仓则以防守线止盈，未持仓等待突破）"

        print(
            f"  - {TURTLE_POOL[code][1]} ({code}) [{last_dt}] | 现价={price:.3f} | "
            f"{ENTRY_WINDOW}日突破线={prev_high:.3f} | MA{TREND_MA_WINDOW}={ma_trend:.3f} | "
            f"ATR={atr:.3f} | 动态防守线={trailing_stop:.3f} -> {status}"
        )


def main() -> None:
    """运行策略 ⑤ 独立回测并输出完整指标与今日通道价位。"""
    end_date = datetime.now().strftime("%Y%m%d")
    data_map = {
        code: load_qfq_daily(code, full_sym, START_DATE, end_date)
        for code, (full_sym, _) in TURTLE_POOL.items()
    }

    req_depth = max(TREND_MA_WINDOW, ENTRY_WINDOW + 2, EXIT_WINDOW + 2, ATR_WINDOW + 2) + 15
    result = aq.run_backtest(
        data=data_map,
        strategy=TurtleAtrTrailingStrategy,
        symbols=list(TURTLE_POOL.keys()),
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=req_depth,
    )

    print_metrics_cn(
        result,
        title=f"策略 ⑤ 海龟突破+ATR 移动止盈成绩单 (突破={ENTRY_WINDOW}日, 止损={ATR_STOP_MULT}*ATR)",
    )
    print_live_turtle_levels(data_map)


if __name__ == "__main__":
    main()
