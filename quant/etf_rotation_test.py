#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四大资产 ETF 20 日动量轮动 + 空仓避险策略本地回测脚本（基于 AKShare + AKQuant）。

🥇 1. 核心宽基/资产 ETF 动量轮动策略（个人量化首选，实盘存活率最高！）

买卖规则（极简却极强）：
每天（或每周五）计算这 4 只 ETF 过去 20 个交易日的涨跌幅；
谁排第一就全仓持有谁（永远待在当前最强势的资产里）；
保命风控条款：如果排第一名的那只过去 20 天涨幅也是 负数（< 0%），说明所有资产都在跌，全部清仓空仓休息！
"""

from datetime import datetime
import math
import akquant as aq
from akquant import Strategy
import akshare as ak
import pandas as pd

try:
    from report_cn import print_metrics_cn
except ImportError:
    from quant.report_cn import print_metrics_cn

# 四大低相关性核心资产池：标的代码 -> (带交易所前缀代码, 中文名称)
ETF_POOL: dict[str, tuple[str, str]] = {
    "510300": ("sh510300", "沪深300ETF"),
    "159915": ("sz159915", "创业板ETF"),
    "513100": ("sh513100", "纳指100ETF"),
    "518880": ("sh518880", "黄金ETF"),
}

LOOKBACK_DAYS = 25  # 动量回看窗口：25 个交易日（约 1 个月）


def fetch_etf_daily(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    拉取单只 ETF 的前复权（qfq）日线行情，并转换为 AKQuant 标准字段格式。
    优先使用腾讯财经前复权接口（不易触发限流且能正确处理 ETF 份额拆分）；失败时用东财接口兜底。
    """
    try:
        df = ak.stock_zh_a_hist_tx(
            symbol=full_symbol,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
    except Exception as exc:
        print(f"  [提示] 腾讯接口拉取 {code} 失败 ({exc})，切换东财前复权接口重试...")
        df = ak.fund_etf_hist_em(
            symbol=code,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
        df = df.rename(columns={
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
        })

    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)


class FourAssetMomentumStrategy(Strategy):
    """
    四大资产动量轮动策略：
    1. 每日对比池内各 ETF 过去 20 个交易日的涨幅；
    2. 全仓（95% 资金，留 5% 防开盘跳空滑点余量）持有动量排名第 1 的 ETF；
    3. 风控规则：若排名第 1 的 ETF 近 20 日涨幅 <= 0，说明全场处于下跌趋势，立即清仓空仓避险。
    """

    def on_start(self) -> None:
        """初始化订阅标的，并显式开启 Rust 历史行情缓冲区。"""
        # AKQuant 默认关闭历史缓存以节省内存，调用 get_history_map 前必须显式开启深度
        self.set_history_depth(LOOKBACK_DAYS + 5)
        self.days_seen = 0
        self.symbols = list(ETF_POOL.keys())
        for sym in self.symbols:
            self.subscribe(sym)

    def on_before_trading(self, trading_date, timestamp) -> None:
        """每个交易日盘前根据前 20 个交易日收盘价计算动量得分并执行权重调仓。"""
        self.days_seen += 1
        # 前 20 个交易日处于数据预热期，缓冲区尚未攒满完整窗口，跳过调仓避免空历史告警
        if self.days_seen <= LOOKBACK_DAYS:
            return

        history_map = self.get_history_map(
            count=LOOKBACK_DAYS,
            symbols=self.symbols,
            field="close",
        )

        scores: dict[str, float] = {}
        for sym, closes in history_map.items():
            if len(closes) < LOOKBACK_DAYS:
                continue
            start_price = float(closes[0])
            end_price = float(closes[-1])
            if start_price > 0 and math.isfinite(start_price) and math.isfinite(end_price):
                scores[sym] = (end_price - start_price) / start_price

        if not scores:
            return

        # 选出动量得分最高的标的
        best_sym, best_score = max(scores.items(), key=lambda item: item[1])

        # 核心避险条款：最强资产也在跌时，清空全部持仓转入现金防守
        if best_score <= 0:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        # 切换到当前最强资产，自动卖出落选资产（设置 2% 容差避免无意义的碎股微调）
        self.rebalance_weights(
            target_weights={best_sym: 0.95},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.02,
        )


def print_latest_live_signal(data_map: dict[str, pd.DataFrame]) -> None:
    """根据最新一个交易日的收盘数据，打印当前实盘轮动排名与操作信号。"""
    print("\n================ 今日最新动量排名与信号 ================")
    ranking: list[tuple[str, str, float, str]] = []
    for code, df in data_map.items():
        if len(df) >= LOOKBACK_DAYS:
            c_start = float(df["close"].iloc[-LOOKBACK_DAYS])
            c_end = float(df["close"].iloc[-1])
            last_date = df["date"].iloc[-1].strftime("%Y-%m-%d")
            mom = (c_end - c_start) / c_start * 100
            ranking.append((code, ETF_POOL[code][1], mom, last_date))

    ranking.sort(key=lambda x: x[2], reverse=True)
    for idx, (code, name, mom, dt_str) in enumerate(ranking, 1):
        print(f"  第 {idx} 名: {name} ({code}) | 近 {LOOKBACK_DAYS} 日涨幅: {mom:+.2f}% (截至 {dt_str})")

    if ranking and ranking[0][2] > 0:
        print(f"\n👉 当前策略信号：【持有 {ranking[0][1]} ({ranking[0][0]})】")
    else:
        print("\n🛡️ 当前策略信号：【全部空仓避险】（所有资产近 20 日动量均为负）")


def main() -> None:
    """拉取数据、执行 AKQuant 回测并输出绩效指标。"""
    start_date = "20251201"
    end_date = datetime.now().strftime("%Y%m%d")

    print(f"[1/2] 正在通过 AKShare 拉取 4 只 ETF ({start_date} ~ {end_date}) 前复权日线...")
    data_map: dict[str, pd.DataFrame] = {}
    for code, (full_symbol, name) in ETF_POOL.items():
        df = fetch_etf_daily(code, full_symbol, start_date, end_date)
        print(f"  - {name} ({code}): 共 {len(df)} 个交易日")
        data_map[code] = df

    print("\n[2/2] 正在使用 AKQuant 执行历史回测（初始本金 10 万，ETF 免印花税，佣金万一）...")
    result = aq.run_backtest(
        data=data_map,
        strategy=FourAssetMomentumStrategy,
        symbols=list(ETF_POOL.keys()),
        initial_cash=100_000.0,
        commission_rate=0.0001,
        history_depth=LOOKBACK_DAYS + 5,
    )

    print_metrics_cn(result, title=f"策略 ① 四大资产ETF动量轮动成绩单 (回看={LOOKBACK_DAYS}日)")

    print_latest_live_signal(data_map)


if __name__ == "__main__":
    main()
