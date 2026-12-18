#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
五大经典量化策略 2022~2026 五年牛熊同台 PK 竞技场（基于 AKShare + AKQuant）。

同台对比阵容（统一初始资金 100,000 元，统一前复权日线）：
  - [基准] 沪深300ETF 买入死拿不动 (Buy & Hold)
  - [策略1] 四大跨国资产 ETF 动量轮动 + 1.5% 换仓缓冲 + 空仓避险
  - [策略2] A股 10 大行业 ETF 风口轮动 + RSRS 大盘择时
  - [策略3] 布林带 (Bollinger) + RSI 震荡市超跌均值回归
  - [策略4] 红利高股息蓝筹个股多因子（风险调整收益+低波）月度调仓（每月仅动1次）
  - [策略5] 海龟 20 日通道突破 + 2.5倍 ATR 吊灯移动止盈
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

# 调低 AKQuant 引擎普通 INFO 日志，让最终五策略对比排行榜更清爽
logging.getLogger("akquant").setLevel(logging.ERROR)

CACHE_DIR = Path(__file__).resolve().parent / ".cache"

# ==================== 1. 各流派标的池定义 ====================

# 策略 1：四大低相关大类资产 ETF
ASSET_4_POOL = {
    "510300": ("sh510300", "沪深300ETF"),
    "159915": ("sz159915", "创业板ETF"),
    "513100": ("sh513100", "纳指100ETF"),
    "518880": ("sh518880", "黄金ETF"),
}

# 策略 2：A 股 10 大核心高弹性行业 ETF（均在 2021 年前上市，覆盖完整 5 年周期）
SECTOR_10_POOL = {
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

# 策略 3：适合震荡高抛低吸的核心宽基与高波动旗手池
MEAN_REV_POOL = {
    "510300": ("sh510300", "沪深300ETF"),
    "159915": ("sz159915", "创业板ETF"),
    "512880": ("sh512880", "证券ETF"),
    "512010": ("sh512010", "医药ETF"),
}

# 策略 4：12 只 2021 年前早已确立的红利高股息/高 ROE 蓝筹股池（覆盖水电/煤炭/银行/家电/石化/建材/基建，不挑后视镜牛股）
DIVIDEND_STOCK_POOL = {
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

# 策略 5：海龟趋势突破核心高弹性标的池
TURTLE_POOL = {
    "159915": ("sz159915", "创业板ETF"),
    "512480": ("sh512480", "半导体ETF"),
    "512880": ("sh512880", "证券ETF"),
    "518880": ("sh518880", "黄金ETF"),
}


# ==================== 2. 带本地磁盘缓存的行情获取 ====================

def load_symbol_qfq(code: str, full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    获取单个标的的前复权日线数据，并自动按日期缓存在本地 quant/.cache/ 目录。
    业务原因：26 个标的同台回测时，本地缓存既避免反复请求触发上游接口限流，又能让二次调参秒级跑完。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{full_symbol}_{start_date}_{end_date}.csv"
    if cache_file.is_file():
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


def load_all_needed_data(start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    """一次性合并拉取五大策略所需的全部去重标的日线。"""
    merged_meta: dict[str, tuple[str, str]] = {}
    for pool in (ASSET_4_POOL, SECTOR_10_POOL, MEAN_REV_POOL, DIVIDEND_STOCK_POOL, TURTLE_POOL):
        merged_meta.update(pool)

    print(f"正在准备 {len(merged_meta)} 个标的 ({start_date} ~ {end_date}) 的前复权日线数据（含本地缓存加速）...")
    all_data: dict[str, pd.DataFrame] = {}
    for code, (full_sym, name) in merged_meta.items():
        all_data[code] = load_symbol_qfq(code, full_sym, start_date, end_date)
    print(f"数据准备完毕，共加载 {len(all_data)} 个标的。\n")
    return all_data


# ==================== 3. 基准与五大流派策略实现 ====================

class BenchmarkHs300Hold(Strategy):
    """基准对照：2022 年首个交易日满仓买入沪深300ETF 并死拿到期末。"""

    def on_start(self) -> None:
        self.entered = False
        self.subscribe("510300")

    def on_bar(self, bar) -> None:
        if not self.entered and bar.symbol == "510300":
            self.rebalance_weights(target_weights={"510300": 0.98}, liquidate_unmentioned=True)
            self.entered = True


class Strategy1MacroEtfMomentum(Strategy):
    """
    策略 ①：四大跨国大类资产 ETF 20 日动量轮动（带 1.5% 换仓缓冲阈值 + 空仓避险）。
    相比裸轮动，新增 1.5% 换仓缓冲带，避免两只标的涨幅接近时反复横跳损耗手续费。
    """

    LOOKBACK = 20
    SWITCH_BUFFER = 0.015

    def on_start(self) -> None:
        self.set_history_depth(self.LOOKBACK + 5)
        self.days_seen = 0
        self.current_holding: str | None = None
        self.symbols = list(ASSET_4_POOL.keys())
        for s in self.symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        self.days_seen += 1
        if self.days_seen <= self.LOOKBACK:
            return

        h_map = self.get_history_map(count=self.LOOKBACK, symbols=self.symbols, field="close")
        scores: dict[str, float] = {}
        for sym, arr in h_map.items():
            if len(arr) >= self.LOOKBACK and math.isfinite(float(arr[0])) and float(arr[0]) > 0:
                scores[sym] = (float(arr[-1]) - float(arr[0])) / float(arr[0])

        if not scores:
            return

        best_sym, best_score = max(scores.items(), key=lambda x: x[1])
        if best_score <= 0:
            self.current_holding = None
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        # 若当前已有持仓且持仓仍为正收益，只有新第一名领先超过 1.5% 时才触发换仓
        if (
            self.current_holding in scores
            and scores[self.current_holding] > 0
            and best_sym != self.current_holding
            and (best_score - scores[self.current_holding]) < self.SWITCH_BUFFER
        ):
            target = self.current_holding
        else:
            target = best_sym
            self.current_holding = target

        self.rebalance_weights(
            target_weights={target: 0.95},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.02,
        )


class Strategy2SectorRsrsRotation(Strategy):
    """
    策略 ②：A 股 10 大行业 ETF 风口轮动 + RSRS（阻力支撑相对强度）大盘择时。
    逻辑：
      1. 利用沪深300 (510300) 近 18 日最高价与最低价的回归斜率序列计算 RSRS 标准化 Z 分数；
      2. 当 RSRS_Z < -0.7 时判定大盘支撑溃败，一键清仓避险；
      3. 大盘安全期，持有 10 大行业 ETF 中近 20 日动量最强的前 2 名（各 47.5%）。
    """

    RSRS_N = 18
    RSRS_M = 120
    MOM_WINDOW = 20

    def on_start(self) -> None:
        self.set_history_depth(self.RSRS_M + self.RSRS_N + 10)
        self.days_seen = 0
        self.sector_symbols = list(SECTOR_10_POOL.keys())
        self.subscribe("510300")
        for s in self.sector_symbols:
            self.subscribe(s)
        self.beta_history: list[float] = []

    def _calc_rsrs_zscore(self) -> float:
        """计算沪深300当前的 RSRS 右偏修正标准分。"""
        highs = self.get_history(count=self.RSRS_N, symbol="510300", field="high")
        lows = self.get_history(count=self.RSRS_N, symbol="510300", field="low")
        if np.isnan(highs).any() or np.isnan(lows).any():
            return 0.0

        x = lows.astype(float)
        y = highs.astype(float)
        x_std = float(np.std(x))
        y_std = float(np.std(y))
        if x_std <= 1e-9 or y_std <= 1e-9:
            return 0.0

        corr = float(np.corrcoef(x, y)[0, 1])
        beta = corr * (y_std / x_std)
        r2 = corr * corr
        self.beta_history.append(beta)
        if len(self.beta_history) > self.RSRS_M:
            self.beta_history = self.beta_history[-self.RSRS_M:]

        if len(self.beta_history) < 30:
            return 0.0
        arr = np.array(self.beta_history, dtype=float)
        std = float(np.std(arr))
        if std <= 1e-9:
            return 0.0
        z = (beta - float(np.mean(arr))) / std
        return z * r2

    def on_before_trading(self, trading_date, timestamp) -> None:
        self.days_seen += 1
        if self.days_seen <= self.MOM_WINDOW:
            return

        rsrs_z = self._calc_rsrs_zscore()
        # 每 3 个交易日检查一次行业轮动，遇到 RSRS 大盘破位信号则当日立即清仓
        if rsrs_z < -0.7:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        if self.days_seen % 3 != 0:
            return

        h_map = self.get_history_map(count=self.MOM_WINDOW, symbols=self.sector_symbols, field="close")
        scores: dict[str, float] = {}
        for sym, closes in h_map.items():
            if not np.isnan(closes).any() and float(closes[0]) > 0:
                scores[sym] = (float(closes[-1]) - float(closes[0])) / float(closes[0])

        positive = sorted(
            ((s, sc) for s, sc in scores.items() if sc > 0),
            key=lambda item: item[1],
            reverse=True,
        )[:2]

        if not positive:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        w = 0.95 / len(positive)
        self.rebalance_weights(
            target_weights={sym: w for sym, _ in positive},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.03,
        )


class Strategy3BollingerRsiMeanReversion(Strategy):
    """
    策略 ③：布林带 (Bollinger Bands) + RSI 震荡均值回归策略（高抛低吸派）。
    逻辑：
      - 低吸买点：收盘价跌破 20 日布林带下轨（MA20 - 1.8*Std）或 RSI(14) < 32（超卖恐慌）；
      - 高抛卖点：反弹越过布林带中上区（MA20 + 0.6*Std）或 RSI(14) > 65（情绪修复）；
      - 止损保护：单笔买入后若遭遇单边深跌超过 -8%，止损腾出仓位防止死扛。
    """

    WINDOW = 20
    RSI_PERIOD = 14

    def on_start(self) -> None:
        self.set_history_depth(35)
        self.days_seen = 0
        self.symbols = list(MEAN_REV_POOL.keys())
        self.active_holdings: dict[str, float] = {}  # symbol -> entry_price
        for s in self.symbols:
            self.subscribe(s)

    @staticmethod
    def _calc_rsi(closes: np.ndarray, period: int = 14) -> float:
        diffs = np.diff(closes[-(period + 1):])
        gains = np.where(diffs > 0, diffs, 0.0)
        losses = np.where(diffs < 0, -diffs, 0.0)
        avg_gain = float(np.mean(gains))
        avg_loss = float(np.mean(losses))
        if avg_loss <= 1e-9:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    def on_before_trading(self, trading_date, timestamp) -> None:
        self.days_seen += 1
        if self.days_seen <= 25:
            return

        h_map = self.get_history_map(count=25, symbols=self.symbols, field="close")
        changed = False

        for sym, closes in h_map.items():
            if np.isnan(closes).any():
                continue
            recent20 = closes[-self.WINDOW:]
            ma20 = float(np.mean(recent20))
            std20 = float(np.std(recent20))
            price = float(closes[-1])
            rsi = self._calc_rsi(closes, self.RSI_PERIOD)

            lower_band = ma20 - 1.8 * std20
            take_profit_band = ma20 + 0.6 * std20

            if sym in self.active_holdings:
                entry = self.active_holdings[sym]
                # 触及均值回归止盈线，或单边破位 -8% 硬止损
                if price >= take_profit_band or rsi > 65.0 or (price - entry) / entry <= -0.08:
                    del self.active_holdings[sym]
                    changed = True
            else:
                if (price <= lower_band or rsi < 32.0) and len(self.active_holdings) < 3:
                    self.active_holdings[sym] = price
                    changed = True

        if changed:
            if not self.active_holdings:
                self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            else:
                # 最多同时拿 3 只超跌标的，每只固定分配 31% 仓位，不满仓时不强行加杠杆
                self.rebalance_weights(
                    target_weights={s: 0.31 for s in self.active_holdings},
                    liquidate_unmentioned=True,
                    rebalance_tolerance=0.02,
                )


class Strategy4DividendLowVolMonthly(Strategy):
    """
    策略 ④：红利高股息 + 低波质量多因子个股轮动（每月仅调仓 1 次！）。
    逻辑：
      - 每隔 20 个交易日（约 1 个月）才运行一次选股打分，平时完全不动；
      - 综合得分 = 60 日风险调整收益（夏普动量） - 年化波动率惩罚，且股价需站在 120 日半年线之上（排除基本面恶化阴跌股）；
      - 每次等权持有排名前 4 的红利蓝筹股。
    """

    REBALANCE_STEP = 20
    HIST_LEN = 125

    def on_start(self) -> None:
        self.set_history_depth(self.HIST_LEN + 5)
        self.days_seen = 0
        self.symbols = list(DIVIDEND_STOCK_POOL.keys())
        for s in self.symbols:
            self.subscribe(s)

    def on_before_trading(self, trading_date, timestamp) -> None:
        self.days_seen += 1
        # 攒够半年线预热数据后，严格每 20 个交易日才调仓 1 次
        if self.days_seen < self.HIST_LEN or (self.days_seen - self.HIST_LEN) % self.REBALANCE_STEP != 0:
            return

        h_map = self.get_history_map(count=self.HIST_LEN, symbols=self.symbols, field="close")
        factor_scores: dict[str, float] = {}

        for sym, closes in h_map.items():
            if np.isnan(closes).any() or float(closes[0]) <= 0:
                continue
            price = float(closes[-1])
            ma120 = float(np.mean(closes[-120:]))
            # 趋势质量过滤：跌破半年线超过 3% 的个股暂不纳入，规避地产链等长期阴跌陷阱
            if price < ma120 * 0.97:
                continue

            c60 = closes[-60:]
            ret60 = (float(c60[-1]) - float(c60[0])) / float(c60[0])
            daily_rets = np.diff(c60) / c60[:-1]
            vol = float(np.std(daily_rets)) * math.sqrt(252)
            if vol <= 1e-6:
                continue

            # 风险调整收益（类夏普因子）减去高波动惩罚，偏好稳健慢牛高股息股
            factor_scores[sym] = (ret60 / vol) - 0.5 * vol

        top4 = sorted(factor_scores.items(), key=lambda x: x[1], reverse=True)[:4]
        if not top4:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
            return

        weight = 0.94 / len(top4)
        self.rebalance_weights(
            target_weights={sym: weight for sym, _ in top4},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.02,
        )


class Strategy5TurtleAtrTrailing(Strategy):
    """
    策略 ⑤：海龟 20 日通道突破 + 2.5 倍 ATR 吊灯动态移动止盈策略。
    逻辑：
      - 买点：收盘价突破过去 20 日最高价，且站在 60 日均线上方（右侧主升浪确认）；
      - 卖点：追踪买入后最高收盘价 peak，一旦跌破 `peak - 2.5 * ATR(14)` 或跌破 10 日最低价，立即止盈/止损。
    """

    ENTRY_WIN = 20
    EXIT_WIN = 10
    MA_WIN = 60
    ATR_WIN = 14

    def on_start(self) -> None:
        self.set_history_depth(70)
        self.days_seen = 0
        self.symbols = list(TURTLE_POOL.keys())
        self.peaks: dict[str, float] = {}
        for s in self.symbols:
            self.subscribe(s)

    def _calc_atr(self, sym: str) -> float:
        highs = self.get_history(count=self.ATR_WIN + 1, symbol=sym, field="high")
        lows = self.get_history(count=self.ATR_WIN + 1, symbol=sym, field="low")
        closes = self.get_history(count=self.ATR_WIN + 1, symbol=sym, field="close")
        trs = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
        )
        return float(np.mean(trs))

    def on_before_trading(self, trading_date, timestamp) -> None:
        self.days_seen += 1
        if self.days_seen <= 65:
            return

        changed = False
        candidate_entries: list[tuple[str, float]] = []

        for sym in self.symbols:
            closes = self.get_history(count=65, symbol=sym, field="close")
            highs = self.get_history(count=25, symbol=sym, field="high")
            lows = self.get_history(count=15, symbol=sym, field="low")
            if np.isnan(closes).any() or np.isnan(highs).any() or np.isnan(lows).any():
                continue

            price = float(closes[-1])
            ma60 = float(np.mean(closes[-self.MA_WIN:]))
            atr = self._calc_atr(sym)

            if sym in self.peaks:
                self.peaks[sym] = max(self.peaks[sym], price)
                prev10_low = float(np.min(lows[-(self.EXIT_WIN + 1):-1]))
                chandelier_stop = self.peaks[sym] - 2.5 * atr
                if price < chandelier_stop or price < prev10_low:
                    del self.peaks[sym]
                    changed = True
            else:
                prev20_high = float(np.max(highs[-(self.ENTRY_WIN + 1):-1]))
                if price > prev20_high and price > ma60:
                    strength = (price - ma60) / ma60
                    candidate_entries.append((sym, strength))

        # 最多同时持有 2 只最强突破标的
        candidate_entries.sort(key=lambda x: x[1], reverse=True)
        for sym, _ in candidate_entries:
            if len(self.peaks) >= 2:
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


# ==================== 4. 统一运行竞技场并汇总对比表 ====================

def extract_metric(result: object, key: str, default: float = 0.0) -> float:
    """从 AKQuant 回测结果对象中安全提取指定指标数值。"""
    df = getattr(result, "metrics_df", None)
    if isinstance(df, pd.DataFrame) and key in df.index:
        return float(df.loc[key, "value"])
    return default


def run_arena() -> None:
    """串联运行基准与 5 大策略回测，打印横向 PK 总榜单。"""
    start_date = "20220101"
    end_date = datetime.now().strftime("%Y%m%d")
    all_data = load_all_needed_data(start_date, end_date)

    arena_specs = [
        (
            "基准: 死拿沪深300不动",
            BenchmarkHs300Hold,
            ["510300"],
            0.0001,
            10,
        ),
        (
            "① 四大资产ETF动量轮动",
            Strategy1MacroEtfMomentum,
            list(ASSET_4_POOL.keys()),
            0.0001,
            30,
        ),
        (
            "② 10大行业ETF+RSRS择时",
            Strategy2SectorRsrsRotation,
            ["510300"] + list(SECTOR_10_POOL.keys()),
            0.0001,
            150,
        ),
        (
            "③ 布林带+RSI震荡回归",
            Strategy3BollingerRsiMeanReversion,
            list(MEAN_REV_POOL.keys()),
            0.0001,
            40,
        ),
        (
            "④ 红利蓝筹多因子(月度)",
            Strategy4DividendLowVolMonthly,
            list(DIVIDEND_STOCK_POOL.keys()),
            0.0005,  # 个股含印花税与佣金按万五计提
            135,
        ),
        (
            "⑤ 海龟突破+ATR移动止盈",
            Strategy5TurtleAtrTrailing,
            list(TURTLE_POOL.keys()),
            0.0001,
            75,
        ),
    ]

    rows: list[dict] = []
    for label, strat_cls, syms, comm, depth in arena_specs:
        sub_data = {s: all_data[s] for s in syms}
        res = aq.run_backtest(
            data=sub_data,
            strategy=strat_cls,
            symbols=syms,
            initial_cash=100_000.0,
            commission_rate=comm,
            history_depth=depth,
        )
        rows.append({
            "策略名称": label,
            "期末资产(元)": f"{extract_metric(res, 'end_market_value'):,.0f}",
            "总收益率": f"{extract_metric(res, 'total_return_pct'):+.2f}%",
            "年化收益": f"{extract_metric(res, 'annualized_return') * 100:+.2f}%",
            "最大回撤": f"{extract_metric(res, 'max_drawdown_pct'):.2f}%",
            "夏普比率": f"{extract_metric(res, 'sharpe_ratio'):.2f}",
            "胜率": f"{extract_metric(res, 'win_rate'):.1f}%",
            "平仓笔数": int(extract_metric(res, "closed_trade_count")),
            "_sort_ret": extract_metric(res, "total_return_pct"),
        })

    # 按总收益率从高到低排序（保留基准对比）
    rows.sort(key=lambda r: r["_sort_ret"], reverse=True)
    summary_df = pd.DataFrame(rows).drop(columns=["_sort_ret"])

    print("================ 2022~2026 五大流派量化策略同台 PK 总榜（初始本金 100,000 元） ================")
    print(summary_df.to_string(index=False))
    print("===============================================================================================")


if __name__ == "__main__":
    run_arena()
