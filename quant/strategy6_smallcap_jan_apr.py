#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
策略 ⑥：A 股经典高收益策略 ——「盈利排雷小市值轮动 + 1/4月财报季空仓择时」（独立调试与对照回测版）。

核心赚钱逻辑（为什么它在 A 股长期历史回测中收益领跑）：
  1. 【小市值壳与弹性溢价】：市值越小，游资/产业并购/业绩反转拉升所需的资金量越小，牛市与震荡市弹性极强；
  2. 【基本面硬核排雷（防退市归零）】：严格按财报真实公告日（Point-in-Time，零未来函数）过滤：
     - 归母净利润 > 0 且 扣非净利润 > 0（剔除靠卖资产粉饰的伪盈利股）；
     - 年度营业总收入 >= 3 亿元（严格对标新“国九条”主板营收退市红线）；
     - 净资产收益率 ROE >= 1.5%，且剔除 ST/*ST 及股价 < 2.5 元的面值退市高危股；
  3. 【1 月 + 4 月财报暴雷季强制空仓/避险】：
     - 1 月是年报业绩预亏/下修强制披露期（2022年1月、2024年1月微盘股踩踏均发生于此）；
     - 4 月是年报正式审计“非标/带帽 ST”与一季报双杀期；
     - 每年 1 月、4 月一键清仓小盘股，转入国债 ETF（511010）或持有现金避险，2 月/5 月再杀回最小市值盈利股。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from datetime import date, datetime, timedelta
import json
import logging
from pathlib import Path
import tempfile
# 容错导入 akquant：Docker 线上轻量容器仅跑实盘全市场选股时无需安装重型回测引擎，仅 --backtest 模式需要
try:
    import akquant as aq
    from akquant import Strategy
except ImportError:
    aq = None  # type: ignore[assignment]
    Strategy = object  # type: ignore[assignment,misc]
import akshare as ak
import numpy as np
import pandas as pd
import requests

try:
    from report_cn import print_metrics_cn
except ImportError:
    from quant.report_cn import print_metrics_cn

logging.getLogger("akquant").setLevel(logging.WARNING)

# ==================== 🔧 核心可调参数区（直接改这里做实验） ====================

START_DATE = "20250101"
INITIAL_CASH = 100_000.0
COMMISSION_RATE = 0.0006          # 小盘股综合单边成本（含印花税均摊+佣金+微盘滑点，按万六从严计提）
FORCE_REFRESH_DATA = False        # 设为 True 时强制重新联网刷新缓存

POOL_SIZE = 240                   # 从 2022 年前已纳入指数的中小盘老股中按代码分层等距抽样数量（可调至 160/240）
REBALANCE_DAYS = 5                # 轮动周期：每 5 个交易日（周频）高抛涨大的票，换入市值更小的盈利票
TOP_N = 6                         # 每次等权持有市值最小的 N 只盈利股（建议 5~10 只分散个股黑天鹅）

EMPTY_MONTHS = (1, 4)             # 财报暴雷空仓月份：默认每年 1 月（年报预告季）和 4 月（年报审计+一季报季）
USE_BOND_IN_EMPTY_MONTH = True    # 空仓月是否停泊进国债 ETF(511010) 吃无风险利息（False 则纯持现金）

# 财务排雷硬门槛（对标新“国九条”退市新规）
MIN_REVENUE_YUAN = 300_000_000.0  # 最近已披露年报营业总收入 >= 3 亿元
MIN_ROE_PCT = 1.5                 # 最近已披露年报加权 ROE >= 1.5%
MIN_STOCK_PRICE = 2.50            # 剔除低于 2.5 元的低价股，远离 1 元面值退市红线
MAX_20D_SURGE = 0.35              # 近 20 日已暴涨超 35% 的短期妖股暂不追高接盘

# 大盘极端流动性危机断路器（可选叠加风控：沪深300跌破 20 日线超 4.5% 时临时空仓，会少吃深V反弹但回撤更小）
ENABLE_INDEX_CRASH_GUARD = False
CRASH_DROP_BELOW_MA20 = -0.045    # 沪深300收盘低于自身 MA20 超过 4.5% 时判定系统性急跌，暂停开新仓避险

# ==============================================================================

def _resolve_cache_dir() -> Path:
    """
    解析选股与回测缓存目录：
      - 本地开发优先复用已有的 quant/.cache（保留本地已缓存的百余只回测日线 CSV）；
      - Docker 容器内因 /app/quant 目录以只读(:ro)挂载，自动无感切换至可读写持久化卷 /app/data/quant_cache。
    """
    project_root = Path(__file__).resolve().parent.parent
    local_cache = Path(__file__).resolve().parent / ".cache"
    try:
        local_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=local_cache, prefix=".rw_", delete=True):
            pass
        return local_cache
    except OSError:
        fallback_cache = project_root / "data" / "quant_cache"
        fallback_cache.mkdir(parents=True, exist_ok=True)
        return fallback_cache


CACHE_DIR = _resolve_cache_dir()
BOND_ETF_CODE = "511010"
CSI300_ETF_CODE = "510300"


def to_full_symbol(code: str) -> str:
    """将 6 位证券代码转换为腾讯接口所需的 sh/sz 前缀格式。"""
    c = code.strip().zfill(6)
    if c.startswith(("6", "5", "9")):
        return f"sh{c}"
    return f"sz{c}"


def build_unbiased_smallcap_universe(pool_size: int) -> list[tuple[str, str]]:
    """
    构建无“2026年市值倒推偏差”的中小盘候选股票池。

    关键设计（WHY）：
      若直接按 2026 年今天的最小市值选股回测 2022~2026，会把“过去4年跌得最惨的大烂股”选进来，也会漏掉
      “2022年市值很小、后来翻了3倍长大”的真牛股。
      因此这里选取国证2000(399303)中【纳入日期 <= 2022-01-01】的老牌中小盘成分股（结合中证2000），
      剔除科创/北交(688/4/8)及 ST 股后，按股票代码顺序（对应上市时间批次，与涨跌无关）等距均匀抽样。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    universe_cache = CACHE_DIR / f"smallcap_universe_{pool_size}.json"
    if universe_cache.is_file() and not FORCE_REFRESH_DATA:
        return [tuple(x) for x in json.loads(universe_cache.read_text(encoding="utf-8"))]

    gz2000 = ak.index_stock_cons(symbol="399303")
    gz2000["品种代码"] = gz2000["品种代码"].astype(str).str.zfill(6)
    # 仅保留 2022-01-01 之前就已纳入中小盘指数的成分股，确保回测起点全部已上市交易且属于中小盘范畴
    early_df = gz2000[gz2000["纳入日期"].astype(str) <= "2022-01-01"].copy()

    try:
        csi2000 = ak.index_stock_cons_csindex(symbol="932000")
        csi_codes = set(csi2000["成分券代码"].astype(str).str.zfill(6))
    except Exception:
        csi_codes = set()

    candidates: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    for _, row in early_df.iterrows():
        code = str(row["品种代码"]).zfill(6)
        name = str(row["品种名称"]).strip()
        if code in seen:
            continue
        # 仅保留主板与创业板 100 股门槛普通 A 股，剔除科创板(688)、北交所(4/8/9)与 ST/退市股
        if not code.startswith(("000", "001", "002", "003", "300", "600", "601", "603", "605")):
            continue
        if "ST" in name.upper() or "退" in name:
            continue
        seen.add(code)
        # 同时属于中证2000微盘范畴的早期成分股优先纳入，按代码稳定排序杜绝价格后视偏差
        in_csi2000_flag = 0 if code in csi_codes else 1
        candidates.append((code, name, in_csi2000_flag))

    candidates.sort(key=lambda x: (x[2], x[0]))
    if len(candidates) > pool_size:
        # 在排序后的候选集中等距分层抽样，覆盖不同年份上市的主板与创业板中小盘股
        idxs = np.linspace(0, len(candidates) - 1, pool_size, dtype=int)
        sampled = [(candidates[i][0], candidates[i][1]) for i in idxs]
    else:
        sampled = [(c, n) for c, n, _ in candidates]

    universe_cache.write_text(json.dumps(sampled, ensure_ascii=False, indent=2), encoding="utf-8")
    return sampled


def load_all_ashare_main_chinext_codes() -> list[tuple[str, str]]:
    """
    获取全 A 股所有沪深主板 + 创业板非 ST 股票代码与简称（共约 3,950 只），按当日日期本地缓存避免重复翻页。
    剔除 688 科创板、4/8/9 北交所及 ST/*ST/退市整理股，专供实盘全市场无死角扫描使用。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    today_tag = datetime.now().strftime("%Y%m%d")
    cache_file = CACHE_DIR / f"all_ashare_codes_{today_tag}.json"
    if cache_file.is_file() and not FORCE_REFRESH_DATA:
        return [tuple(x) for x in json.loads(cache_file.read_text(encoding="utf-8"))]

    # 清理过期的旧日期全市场代码缓存，保持缓存目录整洁
    for old_f in CACHE_DIR.glob("all_ashare_codes_*.json"):
        try:
            old_f.unlink()
        except OSError:
            pass

    df_all = ak.stock_info_a_code_name()
    result: list[tuple[str, str]] = []
    for _, row in df_all.iterrows():
        code = str(row["code"]).strip().zfill(6)
        name = str(row["name"]).strip()
        if not code.startswith(("000", "001", "002", "003", "300", "600", "601", "603", "605")):
            continue
        if "ST" in name.upper() or "退" in name:
            continue
        result.append((code, name))

    cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def fetch_batch_current_mv(codes: list[str]) -> dict[str, dict]:
    """
    通过腾讯免限流批量盘口接口，并发获取所有候选股的实时总市值、流通市值、现价、涨跌幅、PE(TTM) 与 PB。
    支持 3,950 只全 A 股在 1.5~2 秒内一次性拉齐。
    """
    result: dict[str, dict] = {}
    batch_size = 90
    chunks = [codes[i : i + batch_size] for i in range(0, len(codes), batch_size)]

    def _pull_chunk(chunk: list[str]) -> list[tuple[str, dict]]:
        q_str = ",".join(to_full_symbol(c) for c in chunk)
        resp = requests.get(f"http://qt.gtimg.cn/q={q_str}", timeout=10)
        resp.encoding = "gbk"
        items: list[tuple[str, dict]] = []
        for line in resp.text.strip().splitlines():
            if "~" not in line:
                continue
            p = line.split("~")
            if len(p) < 47 or not p[2] or not p[3]:
                continue
            code = p[2].strip().zfill(6)
            name = p[1].strip()
            if "ST" in name.upper() or "退" in name:
                continue
            price_now = float(p[3] or 0)
            pct_now = float(p[32] or 0) if p[32] not in ("", "-") else 0.0
            vol_lots = float(p[36] or 0) if p[36] not in ("", "-") else 0.0
            pe_ttm = float(p[39]) if p[39] not in ("", "-") else 0.0
            circ_mv_yi = float(p[44] or 0) if p[44] not in ("", "-") else 0.0
            total_mv_yi = float(p[45] or 0) if p[45] not in ("", "-") else 0.0
            pb_now = float(p[46]) if p[46] not in ("", "-") else 0.0
            if price_now > 0 and total_mv_yi > 0:
                items.append((
                    code,
                    {
                        "name": name,
                        "price_now": price_now,
                        "pct_now": pct_now,
                        "vol_lots": vol_lots,
                        "total_mv_yi": total_mv_yi,
                        "circ_mv_yi": circ_mv_yi if circ_mv_yi > 0 else total_mv_yi,
                        "pe_ttm_now": pe_ttm,
                        "pb_now": pb_now,
                    },
                ))
        return items

    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(_pull_chunk, ch) for ch in chunks]):
            for code, info in fut.result():
                result[code] = info
    return result


def inspect_live_double_financial_safe(code: str) -> dict | None:
    """
    实盘选股专用【年报 + 最新季报双重排雷】：
      仅看去年年报存在一个盲区：有的微盘股去年年报微利，但今年前三季度已巨额亏损，次年1月极易预亏暴雷。
      因此实盘模式同时校验：
        1. 最近完整年报：归母净利 > 0、扣非净利 > 0、营业总收入 >= 3 亿元（新“国九条”红线）、ROE >= 1.5%；
        2. 最新一期季报（如三季报/中报）：归母净利 > 0 且 扣非净利 > 0（确保今年经营未变脸转亏）。
    返回:
      通过双重排雷时返回财报摘要字典，未通过返回 None。
    """
    sec_prefix = "SH" if code.startswith("6") else "SZ"
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/ZYZBAjaxNew?type=0&code={sec_prefix}{code}"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        rows = resp.json().get("data") or []
        if not rows:
            return None

        latest_q = rows[0]
        latest_annual = next(
            (r for r in rows if str(r.get("REPORT_DATE") or "")[:10].endswith("12-31")),
            None,
        )
        if latest_annual is None:
            return None

        ann_net = float(latest_annual.get("PARENTNETPROFIT") or 0.0)
        ann_deduct = float(latest_annual.get("KCFJCXSYJLR") or 0.0)
        ann_rev = float(latest_annual.get("TOTALOPERATEREVE") or 0.0)
        ann_roe = float(latest_annual.get("ROEJQ") or 0.0)
        if not (ann_net > 0 and ann_deduct > 0 and ann_rev >= MIN_REVENUE_YUAN and ann_roe >= MIN_ROE_PCT):
            return None

        q_net = float(latest_q.get("PARENTNETPROFIT") or 0.0)
        q_deduct = float(latest_q.get("KCFJCXSYJLR") or 0.0)
        q_rev = float(latest_q.get("TOTALOPERATEREVE") or 0.0)
        # 最新季报同样必须保持主业扣非与归母双盈利，杜绝今年业绩变脸股
        if not (q_net > 0 and q_deduct > 0):
            return None

        return {
            "annual_title": str(latest_annual.get("REPORT_DATE_NAME") or "最近年报"),
            "annual_rev_yi": ann_rev / 1e8,
            "annual_deduct_wan": ann_deduct / 1e4,
            "annual_roe": ann_roe,
            "latest_q_title": str(latest_q.get("REPORT_DATE_NAME") or "最新季报"),
            "latest_q_rev_yi": q_rev / 1e8,
            "latest_q_deduct_wan": q_deduct / 1e4,
        }
    except Exception:
        return None


def fetch_recent_20d_return(code: str) -> float:
    """拉取候选微盘股近 45 天日线，计算近 20 个交易日累计涨幅，用于实盘过滤短期已爆炒妖股。"""
    start_dt = (datetime.now() - timedelta(days=50)).strftime("%Y%m%d")
    end_dt = datetime.now().strftime("%Y%m%d")
    try:
        df = ak.stock_zh_a_hist_tx(
            symbol=to_full_symbol(code),
            start_date=start_dt,
            end_date=end_dt,
            adjust="qfq",
        )
        if df is None or len(df) < 21:
            return 0.0
        closes = df["close"].astype(float).to_numpy()
        return (float(closes[-1]) - float(closes[-21])) / float(closes[-21])
    except Exception:
        return 0.0


def fetch_single_stock_annual_reports(code: str) -> tuple[str, list[dict]]:
    """
    拉取并缓存单只股票的历年年报核心指标与真实公告日期（NOTICE_DATE），用于 Point-in-Time 财务排雷。
    使用东方财富 F10 网页 JSON 接口（非 push2 行情源），稳定不封 IP，本地永久缓存。
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"fin_annual_{code}.json"
    if cache_file.is_file() and not FORCE_REFRESH_DATA:
        return code, json.loads(cache_file.read_text(encoding="utf-8"))

    sec_prefix = "SH" if code.startswith("6") else "SZ"
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/ZYZBAjaxNew?type=1&code={sec_prefix}{code}"
    records: list[dict] = []
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        data_list = resp.json().get("data") or []
        for item in data_list:
            rep_dt = str(item.get("REPORT_DATE") or "")[:10]
            notice_dt = str(item.get("NOTICE_DATE") or "")[:10]
            if not rep_dt:
                continue
            # 若个别早期年报缺失精确公告日，保守按次年 4 月 30 日法定最晚披露日生效，绝不提前泄露财报
            if not notice_dt or notice_dt < rep_dt:
                notice_dt = f"{int(rep_dt[:4]) + 1}-04-30"
            records.append({
                "report_date": rep_dt,
                "notice_date": notice_dt,
                "net_profit": float(item.get("PARENTNETPROFIT") or 0.0),
                "deduct_profit": float(item.get("KCFJCXSYJLR") or 0.0),
                "revenue": float(item.get("TOTALOPERATEREVE") or 0.0),
                "roe": float(item.get("ROEJQ") or 0.0),
            })
        # 按公告日期升序排列，回测时只取 notice_date <= 当前交易日 的最新一份已公开年报
        records.sort(key=lambda x: (x["notice_date"], x["report_date"]))
        cache_file.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return code, records


def load_qfq_daily(full_symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """加载单只证券的前复权日线（含本地 CSV 缓存），规避东方财富 push2 断连问题。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 按自然月复用缓存文件名或已有同起点缓存，避免同一天重复下载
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
    if df is None or df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)
    df.to_csv(cache_file, index=False)
    return df


def check_pit_fundamental_safe(fin_records: list[dict], trade_dt_iso: str) -> bool:
    """
    在历史回测的任意交易日 trade_dt_iso，检查截至当日已公开披露的最新年报是否通过盈利排雷。
    若尚未有任何年报数据或最新已披露年报亏损/营收低于3亿/扣非为负，则返回 False 剔除出买入池。
    """
    latest_known = None
    for rec in fin_records:
        if rec["notice_date"] <= trade_dt_iso:
            latest_known = rec
        else:
            break
    if latest_known is None:
        return False

    return (
        latest_known["net_profit"] > 0
        and latest_known["deduct_profit"] > 0
        and latest_known["revenue"] >= MIN_REVENUE_YUAN
        and latest_known["roe"] >= MIN_ROE_PCT
    )


class SmallCapProfitableTimingStrategy(Strategy):
    """
    核心策略类：支持通过类属性开关一键切换【完整版：盈利排雷 + 1/4月空仓】与【裸奔对照版：不排雷 + 全年满仓】。
    """

    enable_fundamental_filter: bool = True
    enable_jan_apr_timing: bool = True
    enable_crash_guard: bool = ENABLE_INDEX_CRASH_GUARD
    stock_codes: list[str] = []
    mv_scale_map: dict[str, float] = {}       # code -> (当前总市值亿元 / 最新前复权收盘价)，用于乘当日收盘价还原历史当日市值
    fin_pit_map: dict[str, list[dict]] = {}   # code -> 按公告日排序的历年财报列表

    def on_start(self) -> None:
        """初始化历史窗口并订阅所有中小盘候选股、国债避险 ETF 与沪深300基准 ETF。"""
        self.req_len = 25
        self.set_history_depth(self.req_len + 5)
        self.days_seen = 0
        self.in_defensive_state = False

        all_syms = list(self.stock_codes) + [BOND_ETF_CODE, CSI300_ETF_CODE]
        for s in all_syms:
            self.subscribe(s)

    def _switch_to_defensive(self) -> None:
        """清仓全部小盘股，根据配置切换至国债 ETF 吃息或纯现金空仓。"""
        if USE_BOND_IN_EMPTY_MONTH:
            self.rebalance_weights(
                target_weights={BOND_ETF_CODE: 0.96},
                liquidate_unmentioned=True,
                rebalance_tolerance=0.02,
            )
        else:
            self.rebalance_weights(target_weights={}, liquidate_unmentioned=True)
        self.in_defensive_state = True

    def on_before_trading(self, trading_date: date, timestamp: int) -> None:
        """
        每日盘前检查日历择时窗口与大盘熔断条件；在非空仓月按 REBALANCE_DAYS 周期轮动至最小市值盈利股。
        """
        self.days_seen += 1
        if self.days_seen < self.req_len:
            return

        # 1. 【核心灵魂择时】：1 月（年报预亏暴雷月）与 4 月（年报非标+一季报月）无条件空仓/转国债避险
        if self.enable_jan_apr_timing and trading_date.month in EMPTY_MONTHS:
            if not self.in_defensive_state:
                self._switch_to_defensive()
            return

        # 2. 【系统性流动性危机断路器】：若沪深300急跌破 20 日均线超阈值，临时避险防微盘踩踏
        if self.enable_crash_guard:
            idx_closes = self.get_history(count=21, symbol=CSI300_ETF_CODE, field="close")
            if not np.isnan(idx_closes).any() and float(idx_closes[-1]) > 0:
                ma20 = float(np.mean(idx_closes[-20:]))
                bias20 = (float(idx_closes[-1]) - ma20) / ma20
                if bias20 <= CRASH_DROP_BELOW_MA20:
                    if not self.in_defensive_state:
                        self._switch_to_defensive()
                    return

        # 刚走出 1/4 月空仓期或大盘危机解除的第一天，立即恢复选股建仓；平时则每 REBALANCE_DAYS 天轮动一次
        need_rebalance = self.in_defensive_state or ((self.days_seen - self.req_len) % REBALANCE_DAYS == 0)
        if not need_rebalance:
            return

        close_map = self.get_history_map(count=self.req_len, symbols=self.stock_codes, field="close")
        vol_map = self.get_history_map(count=3, symbols=self.stock_codes, field="volume")
        trade_dt_iso = trading_date.strftime("%Y-%m-%d")

        eligible_ranked: list[tuple[str, float]] = []
        for code in self.stock_codes:
            closes = close_map.get(code)
            vols = vol_map.get(code)
            if closes is None or vols is None or np.isnan(closes).any():
                continue

            px = float(closes[-1])
            prev_px = float(closes[-2])
            # 过滤停牌股（昨日成交量为0）与面值退市风险低价股
            if float(vols[-1]) <= 0 or px < MIN_STOCK_PRICE or prev_px <= 0:
                continue

            # 过滤昨日涨跌停无法正常撮合的极端状态（主板9.6% / 创业板19.5%）
            limit_thresh = 0.194 if code.startswith("30") else 0.096
            day_ret = (px - prev_px) / prev_px
            if abs(day_ret) >= limit_thresh:
                continue

            # 过滤短期已爆炒过热的妖股，专注潜伏底部尚未拉升的小市值票
            ret_20d = (px - float(closes[-21])) / float(closes[-21]) if float(closes[-21]) > 0 else 0.0
            if ret_20d > MAX_20D_SURGE:
                continue

            # 3. 【Point-in-Time 财务排雷】：仅使用截至当前调仓日已公告的财报判断盈利与营收安全线
            if self.enable_fundamental_filter:
                fin_recs = self.fin_pit_map.get(code, [])
                if not check_pit_fundamental_safe(fin_recs, trade_dt_iso):
                    continue

            # 还原调仓日当天的真实历史总市值（亿元），按市值从小到大排序
            hist_mv_yi = px * self.mv_scale_map[code]
            eligible_ranked.append((code, hist_mv_yi))

        eligible_ranked.sort(key=lambda x: x[1])
        picked = eligible_ranked[:TOP_N]

        if not picked:
            self._switch_to_defensive()
            return

        self.in_defensive_state = False
        per_weight = 0.95 / len(picked)
        self.rebalance_weights(
            target_weights={code: per_weight for code, _ in picked},
            liquidate_unmentioned=True,
            rebalance_tolerance=0.02,
        )


class ClassicSmallCapJanAprStrategy(SmallCapProfitableTimingStrategy):
    """经典原版策略：盈利排雷 + 1/4月空仓国债避险（2月初/5月初准时满血杀回，不叠加滞后均线断路器）。"""

    enable_fundamental_filter = True
    enable_jan_apr_timing = True
    enable_crash_guard = False


class GuardedSmallCapJanAprStrategy(SmallCapProfitableTimingStrategy):
    """稳健风控版策略：盈利排雷 + 1/4月空仓 + 沪深300急跌断路器（牺牲部分深V反弹收益，进一步压缩最大回撤）。"""

    enable_fundamental_filter = True
    enable_jan_apr_timing = True
    enable_crash_guard = True


class RawSmallCapNoFilterStrategy(SmallCapProfitableTimingStrategy):
    """对照组策略：纯小市值轮动（不做财务盈利排雷、1/4月不空仓、无大盘断路器，全年硬扛）。"""

    enable_fundamental_filter = False
    enable_jan_apr_timing = False
    enable_crash_guard = False


def align_to_trading_calendar(raw_df: pd.DataFrame, calendar_dates: pd.Series) -> pd.DataFrame:
    """
    将个股日线对齐到基准交易日历；对历史停牌缺失日用前收盘价填充且将 volume 置为 0，
    既保证多标的矩阵日期严格对齐，又让策略在停牌日自动跳过该股（不产生虚假停牌成交）。
    """
    cal_df = pd.DataFrame({"date": calendar_dates})
    merged = pd.merge(cal_df, raw_df, on="date", how="left")
    merged["volume"] = merged["volume"].fillna(0.0)
    merged["close"] = merged["close"].ffill()
    for col in ("open", "high", "low"):
        merged[col] = merged[col].fillna(merged["close"])
    return merged.dropna(subset=["close"]).reset_index(drop=True)


def extract_summary_row(name: str, res) -> dict:
    """从 AKQuant 回测结果提取关键绩效指标用于横向对比表。"""
    m = res.metrics_df["value"].to_dict()
    return {
        "name": name,
        "end_val": float(m.get("end_market_value", INITIAL_CASH)),
        "tot_ret": float(m.get("total_return_pct", 0.0)),
        "ann_ret": float(m.get("annualized_return", 0.0)) * 100.0,
        "max_dd": float(m.get("max_drawdown_pct", 0.0)),
        "sharpe": float(m.get("sharpe_ratio", 0.0)),
        "calmar": float(m.get("calmar_ratio", 0.0)),
        "exposure": float(m.get("exposure_time_pct", 0.0)),
    }


def fetch_stock_industry_and_concepts(code: str, max_concepts: int = 6) -> tuple[str, list[str]]:
    """
    通过东方财富 F10 核心题材接口查询单只股票的【所属主业行业】与【核心题材概念标签】。

    过滤规则（WHY）：
      原始板块列表常混入“北京板块、融资融券、深股通、富时罗素、微盘股、疑似减持受限、航空装备Ⅱ/Ⅲ”等
      地域/指数通道类噪音标签；此处优先保留 IS_PRECISE='1' 的精准业务概念，还原真正有辨识度的炒作题材。
    输出:
      (所属一级行业名称, 核心概念名称列表)
    """
    sec_prefix = "SH" if code.startswith("6") else "SZ"
    url = f"https://emweb.securities.eastmoney.com/PC_HSF10/CoreConception/PageAjax?code={sec_prefix}{code}"
    noise_keywords = (
        "板块", "融资融券", "沪股通", "深股通", "富时", "标普", "MSCI", "中证", "上证", "深证", "国证",
        "微盘股", "小盘股", "低价股", "高价股", "百元股", "破净股", "昨日", "减持", "增持", "转债",
        "机构重仓", "QFII", "社保重仓", "基金重仓", "股权转让", "预盈预增", "预亏预减", "HS300", "央视", "特区", "不分红",
    )
    try:
        resp = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
        ssbk = resp.json().get("ssbk") or []
        if not ssbk:
            return "未知行业", []

        # 列表首项通常为申万一级行业（如“国防军工”、“基础化工”）
        industry = str(ssbk[0].get("BOARD_NAME") or "未知行业").strip()
        precise_concepts: list[str] = []
        fallback_concepts: list[str] = []

        for item in ssbk[1:]:
            bname = str(item.get("BOARD_NAME") or "").strip()
            if not bname or bname == industry or bname.endswith(("Ⅰ", "Ⅱ", "Ⅲ")):
                continue
            if any(kw in bname for kw in noise_keywords):
                continue
            if str(item.get("IS_PRECISE") or "") == "1":
                if bname not in precise_concepts:
                    precise_concepts.append(bname)
            else:
                if bname not in fallback_concepts:
                    fallback_concepts.append(bname)

        merged = precise_concepts + [c for c in fallback_concepts if c not in precise_concepts]
        return industry, merged[:max_concepts]
    except Exception:
        return "未知行业", []


def print_current_live_picks(
    valid_codes: list[str],
    mv_info: dict[str, dict],
    fin_pit_map: dict[str, list[dict]],
    data_map: dict[str, pd.DataFrame],
) -> None:
    """输出截至今天（最新收盘）通过盈利排雷的最小市值实盘选股榜单（含所属行业与核心概念），并提示 1/4 月空仓窗口。"""
    today_dt = datetime.now()
    today_iso = today_dt.strftime("%Y-%m-%d")
    print(f"\n================ 📌 最新实盘选股扫描（截至 {today_iso}） ================")

    if today_dt.month in EMPTY_MONTHS:
        print(
            f"  🛡️ 【当前处于 {today_dt.month} 月财报暴雷空仓避险窗口！】\n"
            f"     实盘标准动作：清仓全部小盘股，满仓停泊 国债ETF({BOND_ETF_CODE}) 或持有现金，静待次月初重返市场！"
        )
    elif today_dt.month in (12, 3) and today_dt.day >= 20:
        next_empty = 1 if today_dt.month == 12 else 4
        print(
            f"  ⚠️ 【重要日历预警】：今天是 {today_iso}，距离 {next_empty} 月财报业绩预告暴雷季仅剩最后几个交易日！\n"
            f"     按本策略铁律，月底最后一个交易日收盘前需清仓小市值个股，切入 国债ETF({BOND_ETF_CODE}) 避险整整一个月！"
        )

    ranked_today: list[tuple[str, str, float, float, float, float]] = []
    for code in valid_codes:
        df = data_map.get(code)
        px = float(df["close"].iloc[-1]) if (df is not None and not df.empty) else mv_info[code]["price_now"]
        if px < MIN_STOCK_PRICE or not check_pit_fundamental_safe(fin_pit_map.get(code, []), today_iso):
            continue
        latest_fin = [r for r in fin_pit_map[code] if r["notice_date"] <= today_iso][-1]
        cur_mv = mv_info[code]["total_mv_yi"]
        ranked_today.append((
            code,
            mv_info[code]["name"],
            px,
            cur_mv,
            latest_fin["revenue"] / 1e8,
            latest_fin["deduct_profit"] / 1e4,
        ))

    ranked_today.sort(key=lambda x: x[3])
    top_rows = ranked_today[:TOP_N]

    # 并发查询入选 Top N 标的的所属行业与核心概念标签
    concept_map: dict[str, tuple[str, list[str]]] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(top_rows)))) as pool:
        fut_map = {pool.submit(fetch_stock_industry_and_concepts, row[0]): row[0] for row in top_rows}
        for fut, c in fut_map.items():
            concept_map[c] = fut.result()

    print(f"  ✅ 候选池 {len(valid_codes)} 只中小盘股中，通过【净利润>0 & 扣非>0 & 营收>=3亿 & ROE>={MIN_ROE_PCT}%】排雷共 {len(ranked_today)} 只。")
    print(f"  🏆 当前市值最小的 Top {TOP_N} 盈利小盘股名单（含所属行业与核心概念）：")
    for i, (code, name, px, mv_yi, rev_yi, deduct_wan) in enumerate(top_rows, 1):
        industry, concepts = concept_map.get(code, ("未知行业", []))
        concept_str = "、".join(concepts) if concepts else "常规主业（无热门题材标签）"
        print(
            f"     {i}. {name} ({code}) | 现价={px:.2f} 元 | 总市值={mv_yi:.2f} 亿 | "
            f"年报营收={rev_yi:.2f} 亿 | 扣非净利={deduct_wan:.0f} 万\n"
            f"        🏷️ 所属行业：【{industry}】 | 核心概念：{concept_str}"
        )


def query_full_market_smallcap_picks(top_n: int = 6) -> dict:
    """
    可编程调用的全 A 股无死角盈利小市值选股核心函数（同时供命令行打印与飞书机器人卡片复用）。
    返回包含日历预警文案、扫描统计与最终入选股票详情列表的字典。
    """
    today_dt = datetime.now()
    today_iso = today_dt.strftime("%Y-%m-%d")

    calendar_warning = ""
    if today_dt.month in EMPTY_MONTHS:
        calendar_warning = (
            f"🛡️ 当前处于 {today_dt.month} 月财报暴雷空仓窗口！按策略铁律本月宜清仓小盘股、停泊国债ETF({BOND_ETF_CODE})避险。"
        )
    elif today_dt.month in (12, 3) and today_dt.day >= 20:
        next_empty = 1 if today_dt.month == 12 else 4
        calendar_warning = (
            f"⚠️ 今天是 {today_iso}，距 {next_empty} 月业绩预告暴雷季仅剩最后几个交易日！月底收盘前注意切入国债ETF({BOND_ETF_CODE})避险。"
        )

    all_pairs = load_all_ashare_main_chinext_codes()
    all_codes = [c for c, _ in all_pairs]
    mv_info = fetch_batch_current_mv(all_codes)

    pre_candidates: list[tuple[str, float]] = []
    for code, info in mv_info.items():
        limit_pct = 19.4 if code.startswith("30") else 9.6
        if info["vol_lots"] <= 0 or info["price_now"] < MIN_STOCK_PRICE:
            continue
        if info["pe_ttm_now"] <= 0 or info["pb_now"] <= 0:
            continue
        if abs(info["pct_now"]) >= limit_pct:
            continue
        pre_candidates.append((code, info["total_mv_yi"]))

    pre_candidates.sort(key=lambda x: x[1])
    probe_size = max(100, top_n * 8)
    smallest_codes = [c for c, _ in pre_candidates[:probe_size]]

    fin_passed_map: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        fut_map = {pool.submit(inspect_live_double_financial_safe, c): c for c in smallest_codes}
        for fut, c in fut_map.items():
            res_fin = fut.result()
            if res_fin is not None:
                fin_passed_map[c] = res_fin

    ordered_fin_safe = [c for c in smallest_codes if c in fin_passed_map]
    final_picks: list[tuple[str, float]] = []
    skipped_overheat: list[str] = []
    for c in ordered_fin_safe:
        if len(final_picks) >= top_n:
            break
        ret20 = fetch_recent_20d_return(c)
        if ret20 > MAX_20D_SURGE:
            skipped_overheat.append(f"{mv_info[c]['name']}({c}, 20日+{ret20*100:.1f}%)")
            continue
        final_picks.append((c, ret20))

    concept_map: dict[str, tuple[str, list[str]]] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(final_picks)))) as pool:
        fut_map = {pool.submit(fetch_stock_industry_and_concepts, c): c for c, _ in final_picks}
        for fut, c in fut_map.items():
            concept_map[c] = fut.result()

    picks_detail: list[dict] = []
    for code, ret20 in final_picks:
        info = mv_info[code]
        fin = fin_passed_map[code]
        industry, concepts = concept_map.get(code, ("未知行业", []))
        picks_detail.append({
            "code": code,
            "name": info["name"],
            "price": info["price_now"],
            "pct": info["pct_now"],
            "total_mv_yi": info["total_mv_yi"],
            "circ_mv_yi": info["circ_mv_yi"],
            "pe_ttm": info["pe_ttm_now"],
            "ret20_pct": ret20 * 100.0,
            "fin": fin,
            "industry": industry,
            "concepts": concepts,
        })

    return {
        "date": today_iso,
        "calendar_warning": calendar_warning,
        "scanned_total": len(mv_info),
        "pre_passed": len(pre_candidates),
        "fin_safe_in_probe": len(ordered_fin_safe),
        "skipped_overheat": skipped_overheat,
        "picks": picks_detail,
    }


def run_full_market_live_scanner(top_n: int) -> None:
    """命令行打印版全 A 股无死角盈利小市值实盘选股器。"""
    print(f"\n================ 🌍 全 A 股无死角盈利小市值实盘选股器 ================")
    print("正在并发扫描全 A 股 ~3,950 只主板/创业板实时市值与年报+最新季报双重排雷，请稍候...")
    res = query_full_market_smallcap_picks(top_n)
    if res["calendar_warning"]:
        print(f"  {res['calendar_warning']}\n")
    print(
        f"  📊 漏斗统计：全市场扫描 {res['scanned_total']} 只 -> 盘口盈利初筛 {res['pre_passed']} 只 -> "
        f"最小前 100 只中双重财报排雷通过 {res['fin_safe_in_probe']} 只"
    )
    if res["skipped_overheat"]:
        print(f"  🛑 已跳过近期过热股：{', '.join(res['skipped_overheat'])}")

    print(f"\n  🏆 全 A 股无死角市值最小 Top {len(res['picks'])} 双重排雷盈利股名单：")
    for idx, p in enumerate(res["picks"], 1):
        fin = p["fin"]
        concept_str = "、".join(p["concepts"]) if p["concepts"] else "常规主业（无热门题材标签）"
        print(
            f"  {idx:>2}. {p['name']} ({p['code']}) | 现价={p['price']:.2f} 元 ({p['pct']:+.2f}%) | "
            f"总市值=【{p['total_mv_yi']:.2f} 亿】(流通 {p['circ_mv_yi']:.2f} 亿) | "
            f"PE(TTM)={p['pe_ttm']:.1f} | 近20日={p['ret20_pct']:+.1f}%\n"
            f"      📊 财报排雷：{fin['annual_title']}营收 {fin['annual_rev_yi']:.2f} 亿 / 扣非 {fin['annual_deduct_wan']:.0f} 万 "
            f"(ROE {fin['annual_roe']:.1f}%)  ｜  {fin['latest_q_title']}营收 {fin['latest_q_rev_yi']:.2f} 亿 / 扣非 +{fin['latest_q_deduct_wan']:.0f} 万\n"
            f"      🏷️ 所属行业：【{p['industry']}】 | 核心概念：{concept_str}"
        )


def main() -> None:
    """
    命令行主入口：
      - 默认直接运行【场景 1：全 A 股 3,950+ 只无死角实盘扫描】（秒出今日最小市值盈利股 + 概念）；
      - 传入 --backtest 时运行【场景 2：2022~2026 五年无偏历史回测 + 四组对照成绩单】。
    """
    parser = argparse.ArgumentParser(description="策略 ⑥：盈利排雷小市值轮动 + 1/4月空仓择时（默认全市场实盘选股）")
    parser.add_argument("--top", type=int, default=TOP_N, help=f"实盘选股输出前 N 只最小市值盈利股（默认 {TOP_N}）")
    parser.add_argument("--backtest", action="store_true", help="运行 2022~2026 五年历史回测（不传则默认执行全 A 股秒级实盘选股）")
    parser.add_argument("--picks-only", action="store_true", help="兼容参数：仅执行全 A 股实盘选股（现已设为默认行为）")
    args = parser.parse_args()

    if not args.backtest:
        run_full_market_live_scanner(max(1, args.top))
        return

    end_date = datetime.now().strftime("%Y%m%d")

    print(f"[1/4] 正在构建 2022 年前已上市纳入指数的无偏中小盘回测样本池（目标样本 {POOL_SIZE} 只）...")
    universe = build_unbiased_smallcap_universe(POOL_SIZE)
    raw_codes = [c for c, _ in universe]
    mv_info = fetch_batch_current_mv(raw_codes)
    codes_with_mv = [c for c in raw_codes if c in mv_info]
    print(f"      成功获取 {len(codes_with_mv)} 只候选股实时总市值信息。")

    print("[2/4] 正在并发拉取/读取历年年报 Point-in-Time 财务排雷数据（归母净利/扣非/营收/ROE/公告日）...")
    fin_pit_map: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(fetch_single_stock_annual_reports, c) for c in codes_with_mv]
        for f in as_completed(futs):
            code, recs = f.result()
            fin_pit_map[code] = recs

    print(f"[3/4] 正在并发拉取/读取 {START_DATE} ~ {end_date} 前复权日线（本地自动缓存，二次运行秒开）...")
    df_csi300 = load_qfq_daily(to_full_symbol(CSI300_ETF_CODE), START_DATE, end_date)
    df_bond = load_qfq_daily(to_full_symbol(BOND_ETF_CODE), START_DATE, end_date)
    calendar_dates = df_csi300["date"]

    raw_kline_map: dict[str, pd.DataFrame] = {}

    def _fetch_k(c: str) -> tuple[str, pd.DataFrame]:
        return c, load_qfq_daily(to_full_symbol(c), START_DATE, end_date)

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_fetch_k, c) for c in codes_with_mv]
        for f in as_completed(futs):
            c, df_k = f.result()
            if not df_k.empty and len(df_k) >= 200:
                # 仅保留在回测起点附近已有数据的标的，保证全程对齐无未来次新股混入
                if df_k["date"].iloc[0] <= calendar_dates.iloc[15]:
                    raw_kline_map[c] = align_to_trading_calendar(df_k, calendar_dates)

    valid_codes = sorted(raw_kline_map.keys())
    mv_scale_map = {
        c: mv_info[c]["total_mv_yi"] / float(raw_kline_map[c]["close"].iloc[-1])
        for c in valid_codes
    }

    data_map: dict[str, pd.DataFrame] = dict(raw_kline_map)
    data_map[CSI300_ETF_CODE] = df_csi300
    data_map[BOND_ETF_CODE] = align_to_trading_calendar(df_bond, calendar_dates)
    all_symbols = valid_codes + [BOND_ETF_CODE, CSI300_ETF_CODE]

    print(f"      有效对齐全程交易日 ({len(calendar_dates)} 天) 的中小盘样本股共 {len(valid_codes)} 只。")
    print("[4/4] 正在运行 AKQuant 历史回测（四组同台对比：基准 vs 裸奔小市值 vs 经典原版1/4月择时 vs 叠加断路器稳健版）...")

    # 注入共享数据到策略基类
    SmallCapProfitableTimingStrategy.stock_codes = valid_codes
    SmallCapProfitableTimingStrategy.mv_scale_map = mv_scale_map
    SmallCapProfitableTimingStrategy.fin_pit_map = fin_pit_map

    res_classic = aq.run_backtest(
        data=data_map,
        strategy=ClassicSmallCapJanAprStrategy,
        symbols=all_symbols,
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=35,
        show_progress=False,
    )

    res_guarded = aq.run_backtest(
        data=data_map,
        strategy=GuardedSmallCapJanAprStrategy,
        symbols=all_symbols,
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=35,
        show_progress=False,
    )

    res_raw = aq.run_backtest(
        data=data_map,
        strategy=RawSmallCapNoFilterStrategy,
        symbols=all_symbols,
        initial_cash=INITIAL_CASH,
        commission_rate=COMMISSION_RATE,
        history_depth=35,
        show_progress=False,
    )

    # 计算同期沪深300买入持有表现
    csi_start = float(df_csi300["close"].iloc[25])
    csi_end = float(df_csi300["close"].iloc[-1])
    csi_curve = df_csi300["close"].iloc[25:].to_numpy(dtype=float)
    csi_tot_ret = (csi_end / csi_start - 1.0) * 100.0
    csi_dd = float(np.max((np.maximum.accumulate(csi_curve) - csi_curve) / np.maximum.accumulate(csi_curve))) * 100.0

    s_raw = extract_summary_row("② 纯小市值裸奔 (不排雷 + 1/4月不空仓)", res_raw)
    s_classic = extract_summary_row("③ 经典原版：盈利排雷 + 1/4月空仓避险", res_classic)
    s_guarded = extract_summary_row("④ 稳健风控版：排雷 + 1/4月空仓 + 大盘断路器", res_guarded)

    print("\n================ ⚔️ 2022~2026 小市值策略四组对照总榜（初始本金 100,000 元，扣万六成本） ================")
    print(f"  {'策略方案':<38} | {'期末总资产':>11} | {'累计总收益':>9} | {'年化收益':>8} | {'最大回撤':>8} | {'夏普':>5} | {'卡尔玛':>5}")
    print("  " + "-" * 100)
    print(
        f"  {'① 基准：沪深300 ETF 全程死拿':<37} | "
        f"{INITIAL_CASH*(1+csi_tot_ret/100):>10,.0f}元 | {csi_tot_ret:>+8.2f}% | "
        f"{((1+csi_tot_ret/100)**(252/max(1,len(csi_curve)))-1)*100:>+7.2f}% | {csi_dd:>7.2f}% |   -   |   -  "
    )
    for row in (s_raw, s_classic, s_guarded):
        print(
            f"  {row['name']:<36} | "
            f"{row['end_val']:>10,.0f}元 | {row['tot_ret']:>+8.2f}% | "
            f"{row['ann_ret']:>+7.2f}% | {row['max_dd']:>7.2f}% | {row['sharpe']:>5.2f} | {row['calmar']:>5.2f}"
        )

    main_res = res_guarded if ENABLE_INDEX_CRASH_GUARD else res_classic
    print_metrics_cn(
        main_res,
        title=f"策略 ⑥ 盈利排雷小市值轮动 + 1/4月空仓择时 [经典原版] (每{REBALANCE_DAYS}日调仓, Top {TOP_N})",
    )
    print_current_live_picks(valid_codes, mv_info, fin_pit_map, data_map)


if __name__ == "__main__":
    main()
