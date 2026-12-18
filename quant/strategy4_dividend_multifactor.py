#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略 ④：红利高股息蓝筹 + 低波质量多因子选股策略（月度调仓独立调试版）。

适用场景：不想天天盯盘、每月仅调仓 1 次，追求低回撤稳健复利的个股价值投资派。
调试建议：
  1. 调整 TOP_N（如每次选前 3 只 vs 前 5 只）和 REBALANCE_DAYS（如 20 日月度调仓 vs 60 日季度调仓）；
  2. 调整 VOL_PENALTY（低波动偏好权重）和 TREND_MA_DAYS（半年线 120 vs 年线 200 质量保护）；
  3. 可以在 DIVIDEND_STOCK_POOL 中增删你关注的高股息央国企或消费白马。
"""

from __future__ import annotations

from datetime import datetime
import logging
import math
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
COMMISSION_RATE = 0.0005          # 个股综合交易成本（含印花税+佣金，按万五计提）
FORCE_REFRESH_DATA = False        # 设为 True 时强制重新联网拉取最新行情

# 12 只核心红利高股息 / 高 ROE 蓝筹候选池：股票代码 -> (腾讯前复权代码, 股票名称)
DIVIDEND_STOCK_POOL: dict[str, tuple[str, str]] = {
    "601088": ("sh601088", "中国神华"),
    "600900": ("sh600900", "长江电力"),
    "000333": ("sz000333", "美的集团"),
    "000651": ("sz000651", "格力电器"),
    "601398": ("sh601398", "工商银行"),
    "600036": ("sh600036", "招商银行"),
    "601288": ("sh601288", "农业银行"),
    "600028": ("sh600028", "中国石化"),
    "601006": ("sh601006", "大秦铁路"),
    "600585": ("sh600585", "海螺水泥"),
    "601668": ("sh601668", "中国建筑"),
    "600050": ("sh600050", "中国联通"),
}

REBALANCE_DAYS = 20               # 调仓周期：每 20 个交易日（约每月 1 次）
TOP_N = 4                         # 每次等权持有的股票数量
MOM_DAYS = 60                     # 风险调整收益评估窗口（60 个交易日，约 1 个季度）
TREND_MA_DAYS = 120               # 趋势保护均线（跌破半年线 3% 以上暂不买入，规避基本面恶化陷阱）
VOL_PENALTY = 0.5                 # 波动率惩罚系数（越大越偏爱走势平稳如水电/银行的慢牛股）

# ==============================================================================

CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_qfq_daily(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载单只个股的前复权日线（含分红再投资复权），优先读取本地缓存。"""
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


def score_single_stock(closes: np.ndarray) -> tuple[bool, float, float, float]:
    """
    计算单只股票的多因子综合得分。
    输出：(是否通过趋势质量门槛, 综合因子得分, 近 MOM_DAYS 收益率, 年化波动率)。
    """
    price = float(closes[-1])
    ma_trend = float(np.mean(closes[-TREND_MA_DAYS:]))
    above_trend = price >= ma_trend * 0.97

    c_win = closes[-MOM_DAYS:]
    ret = (float(c_win[-1]) - float(c_win[0])) / float(c_win[0])
    daily_rets = np.diff(c_win) / c_win[:-1]
    vol = float(np.std(daily_rets)) * math.sqrt(252)
    if vol <= 1e-6:
        return False, -999.0, ret, 0.0

    # 核心多因子公式：季度夏普动量 - 波动率惩罚
    score = (ret / vol) - VOL_PENALTY * vol
    return above_trend, score, ret, vol


class DividendLowVolMonthlyStrategy(Strategy):
    """每 REBALANCE_DAYS 个交易日对红利蓝筹池执行一次多因子打分，等权持有前 TOP_N 名。"""

    def on_start(self) -> None:
        """初始化历史缓冲区并订阅红利股票池。"""
        self.req_len = max(TREND_MA_DAYS, MOM_DAYS) + 5
        self.set_history_depth(self.req_len + 5)
        self.days_seen = 0
        self.symbols = list(DIVIDEND_STOCK_POOL.keys())
        for s in self.symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        """仅在月度调仓日运行打分与再平衡，其余交易日完全躺平不动。"""
        self.days_seen += 1
        if self.days_seen < self.req_len or (self.days_seen - self.req_len) % REBALANCE_DAYS != 0:
            return

        h_map = self.get_history_map(count=self.req_len, symbols=self.symbols, field="close")
        factor_scores: dict[str, float] = {}

        for sym, closes in h_map.items():
            if np.isnan(closes).any() or float(closes[0]) <= 0:
                continue
            passed, score, _, _ = score_single_stock(closes)
            if passed:
                factor_scores[sym] = score

        selected = sorted(factor_scores.items(), key=lambda x: x[1], reverse=True)[:TOP_N]
        if not selected:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        weight = 0.94 / len(selected)
        self.rebalance_weights(
            target_weights={sym: weight for sym, _ in selected},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.02,
        )


def print_latest_stock_ranking(data_map: dict[str, pd.DataFrame]) -> None:
    """打印最新交易日 12 只红利蓝筹股的多因子打分明细与本期入选组合。"""
    print("\n================ 策略 ④ 今日最新红利多因子打分榜 ================")
    rows: list[tuple[str, str, bool, float, float, float, str]] = []
    for code, df in data_map.items():
        closes = df["close"].to_numpy(dtype=float)
        req_len = max(TREND_MA_DAYS, MOM_DAYS)
        if len(closes) >= req_len:
            passed, score, ret, vol = score_single_stock(closes)
            dt_str = df["date"].iloc[-1].strftime("%Y-%m-%d")
            rows.append((code, DIVIDEND_STOCK_POOL[code][1], passed, score, ret * 100, vol * 100, dt_str))

    rows.sort(key=lambda r: (r[2], r[3]), reverse=True)
    picked: list[str] = []
    for idx, (code, name, passed, score, ret_pct, vol_pct, dt_str) in enumerate(rows, 1):
        status = "✅ 半年线上" if passed else "❌ 破位剔除"
        mark = ""
        if passed and len(picked) < TOP_N:
            picked.append(f"{name}({code})")
            mark = " ⭐ [入选持仓]"
        print(
            f"  {idx:>2}. {name} ({code}) | 得分={score:+.2f} | 近{MOM_DAYS}日={ret_pct:+.2f}% | "
            f"年化波动={vol_pct:.1f}% | {status}{mark}"
        )

    if picked:
        print(f"\n👉 本期应等权持有 ({len(picked)} 只): {'、'.join(picked)}")
    else:
        print("\n🛡️ 所有候选股均跌破半年线保护，当前信号：【空仓防守】")


def main() -> None:
    """运行策略 ④ 独立回测并输出完整指标与当期选股名单。"""
    end_date = datetime.now().strftime("%Y%m%d")
    data_map = {
        code: load_qfq_daily(code, full_sym, START_DATE, end_date)
        for code, (full_sym, _) in DIVIDEND_STOCK_POOL.items()
    }

    req_depth = max(TREND_MA_DAYS, MOM_DAYS) + 15
    result = aq.run_backtest(
        data=data_map,
        strategy=DividendLowVolMonthlyStrategy,
        symbols=list(DIVIDEND_STOCK_POOL.keys()),
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=req_depth,
    )

    print_metrics_cn(
        result,
        title=f"策略 ④ 红利蓝筹多因子回测成绩单 (每 {REBALANCE_DAYS} 日调仓, Top {TOP_N})",
    )
    print_latest_stock_ranking(data_map)


if __name__ == "__main__":
    main()
