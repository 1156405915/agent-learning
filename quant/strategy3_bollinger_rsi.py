#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略 ③：布林带 (Bollinger Bands) + RSI 震荡市均值回归策略（独立调试版）。

  布林带 / 动态网格均值回归策略（专吃“横盘震荡”派）
为什么需要它：刚才的动量策略最喜欢单边大涨或单边大跌，最怕不死不活的横盘震荡（刚涨两天追进去，跌两天又割肉）。而 A 股偏偏有 70% 的时间在震荡！这套策略刚好反过来，专赚震荡市的钱。
核心规则（机器高抛低吸）：
挑一只长期不会死、弹性足的宽基或行业 ETF（如沪深300、恒生科技、证券 ETF）；
用 布林带（Bollinger Bands）+ RSI 超买超卖指标：当价格砸穿布林带下轨且 RSI < 30（极度恐慌超跌）时分批买进；反弹触及中轨或上轨（RSI > 70 情绪过热）时果断卖出落袋。
亮点：胜率通常高达 65%～75%。很多老手会拿 一半资金跑“动量趋势”，一半资金跑“均值回归”——单边市动量赚钱，震荡市回归薅差价，两边都不闲着。

适用场景：横盘震荡市“逢恐慌超跌低吸、逢情绪修复高抛”。
调试建议：
  1. 试着把 ENABLE_TREND_FILTER 改成 True（只在大周期年线未崩盘时抄底），观察能否避开 2022 单边熊市接飞刀；
  2. 调整 RSI_BUY（如 28~35）、BOLL_LOWER_K（如 1.8~2.2）和 HARD_STOP_LOSS（如 -0.06 ~ -0.12）。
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

START_DATE = "20251201"
INITIAL_CASH = 100_000.0
COMMISSION_RATE = 0.0001          # ETF 佣金率（万一，免印花税）
FORCE_REFRESH_DATA = True         # 设为 True 时强制重新联网拉最新数据

# 标的池：标的代码 -> (腾讯前复权代码, 中文名称)
MEAN_REV_POOL: dict[str, tuple[str, str]] = {
    "510300": ("sh510300", "沪深300ETF"),
    "159915": ("sz159915", "创业板ETF"),
    "512880": ("sh512880", "证券ETF"),
    "512010": ("sh512010", "医药ETF"),
}

BOLL_WINDOW = 20                  # 布林带均线周期
BOLL_LOWER_K = 1.8                # 下轨标准差倍数（越大代表要求跌得越深才买）
BOLL_UPPER_K = 0.6                # 止盈离场标准差倍数（0.0 代表回到中轨就卖，2.0 代表摸到上轨才卖）

RSI_PERIOD = 14                   # RSI 计算周期
RSI_BUY = 32.0                    # RSI 超卖买入阈值（通常 25~35）
RSI_SELL = 65.0                   # RSI 超买止盈阈值（通常 60~75）

MAX_HOLDINGS = 3                  # 最多同时抄底几只标的
POSITION_PER_SYMBOL = 0.31        # 每只标的分配仓位比例（3 * 0.31 = 93%）
HARD_STOP_LOSS = -0.08            # 单笔硬止损线（例如 -0.08 代表买进后继续跌 8% 认错止损）

# 💡 进阶开关：是否开启 120 日半年线趋势过滤（开启后不在单边空头熊市里盲目抄底）
ENABLE_TREND_FILTER = False
TREND_MA_WINDOW = 120

# ==============================================================================

CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_qfq_daily(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载单个标的的前复权日线数据，默认优先命中本地缓存以实现秒级调参回测。"""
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


def calc_rsi(closes: np.ndarray, period: int = 14) -> float:
    """根据收盘价序列计算 RSI 相对强弱指标（0~100）。"""
    diffs = np.diff(closes[-(period + 1):])
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss <= 1e-9:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


class BollingerRsiMeanReversionStrategy(Strategy):
    """布林带下轨 / RSI 超卖低吸，回归中上轨止盈，附带破位硬止损与可选大趋势过滤。"""

    def on_start(self) -> None:
        """初始化历史缓存长度并订阅标的池。"""
        self.req_len = max(BOLL_WINDOW, RSI_PERIOD + 2, TREND_MA_WINDOW if ENABLE_TREND_FILTER else 25) + 5
        self.set_history_depth(self.req_len + 5)
        self.days_seen = 0
        self.symbols = list(MEAN_REV_POOL.keys())
        self.active_holdings: dict[str, float] = {}  # 记录持仓标的 -> 建仓参考价
        for s in self.symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        """每日盘前评估各标的超买超卖状态并执行调仓。"""
        self.days_seen += 1
        if self.days_seen <= self.req_len:
            return

        h_map = self.get_history_map(count=self.req_len, symbols=self.symbols, field="close")
        changed = False

        for sym, closes in h_map.items():
            if np.isnan(closes).any():
                continue

            recent_boll = closes[-BOLL_WINDOW:]
            ma = float(np.mean(recent_boll))
            std = float(np.std(recent_boll))
            price = float(closes[-1])
            rsi = calc_rsi(closes, RSI_PERIOD)

            lower_band = ma - BOLL_LOWER_K * std
            take_profit_band = ma + BOLL_UPPER_K * std

            if sym in self.active_holdings:
                entry_price = self.active_holdings[sym]
                pnl_pct = (price - entry_price) / entry_price
                # 止盈条件：反弹触及目标轨 或 RSI 进入强势区；止损条件：跌幅触及硬止损阈值
                if price >= take_profit_band or rsi >= RSI_SELL or pnl_pct <= HARD_STOP_LOSS:
                    del self.active_holdings[sym]
                    changed = True
            else:
                # 若开启长周期趋势过滤，仅在价格不低于半年线 3% 时才允许逢低接盘
                if ENABLE_TREND_FILTER:
                    trend_ma = float(np.mean(closes[-TREND_MA_WINDOW:]))
                    if price < trend_ma * 0.97:
                        continue

                if (price <= lower_band or rsi <= RSI_BUY) and len(self.active_holdings) < MAX_HOLDINGS:
                    self.active_holdings[sym] = price
                    changed = True

        if changed:
            if not self.active_holdings:
                self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            else:
                self.rebalance_weights(
                    target_weights={s: POSITION_PER_SYMBOL for s in self.active_holdings},
                    liquidate_unmentioned=True,
                    rebalance_tolerance=0.02,
                )


def print_live_diagnostics(data_map: dict[str, pd.DataFrame]) -> None:
    """打印截至最新收盘日各标的的布林带位置、RSI 指标与操作提示。"""
    print("\n================ 策略 ③ 今日最新指标诊断 ================")
    for code, df in data_map.items():
        closes = df["close"].to_numpy(dtype=float)
        last_dt = df["date"].iloc[-1].strftime("%Y-%m-%d")
        price = float(closes[-1])
        ma = float(np.mean(closes[-BOLL_WINDOW:]))
        std = float(np.std(closes[-BOLL_WINDOW:]))
        lower = ma - BOLL_LOWER_K * std
        upper_tp = ma + BOLL_UPPER_K * std
        rsi = calc_rsi(closes, RSI_PERIOD)

        if price <= lower or rsi <= RSI_BUY:
            signal = "🟢 超卖区（触发低吸条件）"
        elif price >= upper_tp or rsi >= RSI_SELL:
            signal = "🔴 修复/超买区（触发止盈条件）"
        else:
            signal = "⚪ 中性震荡区（观望/持仓等待）"

        print(
            f"  - {MEAN_REV_POOL[code][1]} ({code}) [{last_dt}] | "
            f"现价={price:.3f} | 下轨={lower:.3f} | 止盈线={upper_tp:.3f} | RSI={rsi:.1f} -> {signal}"
        )


def main() -> None:
    """运行策略 ③ 独立回测并输出完整指标与今日信号。"""
    end_date = datetime.now().strftime("%Y%m%d")
    data_map = {
        code: load_qfq_daily(code, full_sym, START_DATE, end_date)
        for code, (full_sym, _) in MEAN_REV_POOL.items()
    }

    req_depth = max(BOLL_WINDOW, RSI_PERIOD + 2, TREND_MA_WINDOW if ENABLE_TREND_FILTER else 25) + 15
    result = aq.run_backtest(
        data=data_map,
        strategy=BollingerRsiMeanReversionStrategy,
        symbols=list(MEAN_REV_POOL.keys()),
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=req_depth,
    )

    print_metrics_cn(
        result,
        title=f"策略 ③ 布林带+RSI 回测成绩单 (趋势过滤={ENABLE_TREND_FILTER}, 止损={HARD_STOP_LOSS:.0%})",
    )
    print_live_diagnostics(data_map)


if __name__ == "__main__":
    main()
