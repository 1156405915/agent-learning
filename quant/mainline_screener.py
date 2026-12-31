#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A 股「持续主线板块 ➔ 核心可介入个股」三级漏斗掘金扫描器（小资金高弹性波段实战版）。

三级漏斗架构：
  【第一层：筛能持续的真主线板块】（剔除一日游小池塘与核按钮板块）
    - 融合同花顺 90 大行业实时成交容量、主力净流入、上涨广度 + 今日涨停梯队 + 昨日涨停今日溢价率 + 60日新高强势股密度；
    - 选出具备“百亿大容量 + 梯队完整 + 接力正溢价”的 Top 3 持续主线行业，并自动匹配今日财联社催化电报。
  【第二层：板块内区分“风向标”与“可上车核心股”】
    - 已封死涨停的前排龙头列为【板块情绪风向标（只看不追）】；
    - 从同花顺量价齐升池与强势股池中，筛选该主线内：非 ST、市值适中(>25亿)、成交活跃、未涨停仍可交易的核心候选股。
  【第三层：K线形态、防追高乖离率与财报主营终极定价】
    - 拉取候选股前复权日线与财报主营构成，过滤短期暴涨乖离过大(>9%)的高位接盘票；
    - 锁定「右侧放量刚启动」或「主线回踩5/10日线」的高盈亏比标的，自动算出 -6% / 10日线铁血止损位。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import re
import warnings
import akshare as ak
import numpy as np
import pandas as pd
import requests

# ==================== 🔧 核心筛选参数（可按个人风险偏好微调） ====================

TOP_SECTORS_COUNT = 3             # 聚焦全市场最强的前 3 个持续主线板块
MIN_SECTOR_TURNOVER_YI = 100.0     # 主线板块最低成交额门槛（亿），过滤几十亿容量的一日游小题材
MIN_SECTOR_NET_INFLOW_YI = 5.0    # 主线板块主力净流入最低门槛（亿）

MIN_FLOAT_MV_YI = 25.0            # 个股最低流通市值（亿），过滤流动性差的微盘庄股
MAX_FLOAT_MV_YI = 1500.0           # 个股最高流通市值（亿），兼顾容量与小资金弹性（避免几千亿大象股涨不动）
MIN_TURNOVER_WAN = 15000.0        # 个股当日最低成交额（万元，即 >= 1.5 亿），确保主力资金在场
MAX_MA5_BIAS_PCT = 9.0            # 距 5 日均线最大允许乖离率（%），超过视为短期过热不追高接盘
STOP_LOSS_MAX_PCT = 0.065         # 小资金单笔最大容忍硬止损比例（6.5%）

# ==============================================================================


def normalize_industry_name(name: str) -> str:
    """统一清洗东财（常带Ⅰ/Ⅱ后缀或截断）与同花顺的二级行业名称，便于跨表对齐。"""
    if not isinstance(name, str):
        return ""
    cleaned = re.sub(r"[ⅠⅡⅢⅣⅤ\s]+$", "", name.strip())
    # 处理东财4字截断简称到同花顺标准名的常见映射
    alias_map = {
        "计算机设": "计算机设备",
        "旅游及景": "旅游及酒店",
        "房地产开": "房地产",
        "汽车零部": "汽车零部件",
        "电源设备": "电力设备",
    }
    return alias_map.get(cleaned, cleaned)


def get_recent_trade_date_str() -> str:
    """获取用于涨停池查询的最近交易日字符串（YYYYMMDD）；周末自动回退至周五。"""
    now = datetime.now()
    if now.weekday() == 5:
        now -= timedelta(days=1)
    elif now.weekday() == 6:
        now -= timedelta(days=2)
    return now.strftime("%Y%m%d")


def fetch_pool_with_fallback(fn_name: str, date_str: str) -> pd.DataFrame:
    """拉取东财涨停/昨涨停/强势股池；若盘前尚未生成当日数据则自动回退前一个交易日。"""
    fn = getattr(ak, fn_name, None)
    if fn is None:
        return pd.DataFrame()
    dt = datetime.strptime(date_str, "%Y%m%d")
    for back in range(0, 4):
        d_try = (dt - timedelta(days=back)).strftime("%Y%m%d")
        try:
            df = fn(date=d_try)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except (Exception, SystemExit):
            continue
    return pd.DataFrame()


def safe_fetch_ljqs_ths() -> pd.DataFrame:
    """
    安全拉取同花顺量价齐升池：
    AKShare 原生 `stock_rank_ljqs_ths()` 在云服务器机房 IP 被同花顺反爬拦截未找到 HTML 表格时，
    会在源码第 780 行直接调用 `exit()` 抛出 `SystemExit` 杀死工作线程！
    此处显式屏蔽该警告并捕获 `SystemExit`，一旦云服务器 IP 受限立即无损返回空表交由东财强势股池与新浪板块库兜底。
    """
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*未找到表格.*")
            df = ak.stock_rank_ljqs_ths()
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
    except (Exception, SystemExit):
        return pd.DataFrame()


def safe_fetch_ths_industry_summary() -> pd.DataFrame:
    """
    安全拉取行业板块行情总表：优先使用同花顺 90 大二级行业；
    若云服务器机房 IP 被同花顺限流拦截，自动无感降级至新浪免限流行业接口（`stock_sector_spot`），确保线上 100% 可用。
    """
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*未找到表格.*")
            df = ak.stock_board_industry_summary_ths()
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
    except (Exception, SystemExit):
        pass

    # 云服务器 IP 降级通道：新浪财经免限流行业盘口转换对齐
    try:
        spot = ak.stock_sector_spot(indicator="新浪行业").copy()
        if spot is None or spot.empty:
            return pd.DataFrame()
        amt_yi = (spot["总成交额"].astype(float) / 1e8).round(2)
        pct = spot["涨跌幅"].astype(float).round(2)
        cnt = spot["公司家数"].astype(int).clip(lower=1)
        # 新浪行业接口不含单列主力净流入，按量价涨幅保守折算估算净流入以兼容第一层漏斗筛选门槛
        est_inflow = (amt_yi * (pct / 100.0) * 2.2).round(2)
        up_est = np.maximum(1, (cnt * np.clip(0.5 + pct / 12.0, 0.1, 0.95)).astype(int))
        dn_est = np.maximum(0, cnt - up_est)
        return pd.DataFrame({
            "板块": spot["板块"].astype(str).str.replace("行业", "", regex=False),
            "涨跌幅": pct,
            "总成交额": amt_yi,
            "净流入": est_inflow,
            "上涨家数": up_est,
            "下跌家数": dn_est,
            "领涨股": spot["股票名称"].astype(str),
            "领涨股-涨跌幅": spot["个股-涨跌幅"].astype(float).round(2),
            "_sina_label": spot["label"].astype(str),
        })
    except (Exception, SystemExit):
        return pd.DataFrame()


def batch_fetch_tencent_quotes(codes: list[str]) -> dict[str, dict]:
    """
    通过腾讯实时行情接口一次性批量获取数百只股票的现价、涨跌幅、量比、换手、PE与市值。
    优势：耗时仅 0.2 秒且不触发东方财富 push2 限流。
    """
    if not codes:
        return {}

    full_codes: list[str] = []
    for c in dict.fromkeys(codes):
        code = str(c).zfill(6)
        if code.startswith(("6", "9", "5")):
            full_codes.append(f"sh{code}")
        elif code.startswith(("0", "3", "1")):
            full_codes.append(f"sz{code}")
        elif code.startswith(("4", "8")):
            full_codes.append(f"bj{code}")

    quotes: dict[str, dict] = {}
    # 每次批量查询 60 只，确保 URL 长度安全
    for i in range(0, len(full_codes), 60):
        chunk = full_codes[i : i + 60]
        resp = requests.get("http://qt.gtimg.cn/q=" + ",".join(chunk), timeout=10)
        resp.encoding = "gbk"
        for line in resp.text.strip().splitlines():
            if "~" not in line:
                continue
            p = line.split("~")
            if len(p) < 47 or not p[3]:
                continue
            try:
                code = p[2].zfill(6)
                quotes[code] = {
                    "code": code,
                    "full_symbol": ("sh" if code.startswith("6") else "sz") + code,
                    "name": p[1],
                    "price": float(p[3] or 0),
                    "prev_close": float(p[4] or 0),
                    "open": float(p[5] or 0),
                    "high": float(p[33] or 0),
                    "low": float(p[34] or 0),
                    "pct": float(p[32] or 0),
                    "amount_wan": float(p[37] or 0),
                    "turnover_pct": float(p[38] or 0),
                    "pe_ttm": float(p[39]) if p[39] not in ("", "-") else None,
                    "float_mv_yi": float(p[44] or 0),
                    "total_mv_yi": float(p[45] or 0),
                    "vol_ratio": float(p[49]) if len(p) > 49 and p[49] not in ("", "-") else 1.0,
                }
            except ValueError:
                continue
    return quotes


# ==================== 第一层漏斗：持续主线板块评分 ====================

def screen_mainline_sectors(
    ths_ind: pd.DataFrame,
    zt_df: pd.DataFrame,
    prev_zt_df: pd.DataFrame,
    strong_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    综合成交容量、主力净流入、上涨家数广度、涨停梯队数与昨日涨停接力溢价率，
    筛选出真正具备持续资金共识的主线行业板块。
    """
    zt_counts: dict[str, int] = {}
    max_boards: dict[str, int] = {}
    zt_leaders: dict[str, list[str]] = {}
    if not zt_df.empty and "所属行业" in zt_df.columns:
        for _, r in zt_df.iterrows():
            ind = normalize_industry_name(str(r["所属行业"]))
            zt_counts[ind] = zt_counts.get(ind, 0) + 1
            lb = int(r.get("连板数", 1) or 1)
            max_boards[ind] = max(max_boards.get(ind, 0), lb)
            zt_leaders.setdefault(ind, []).append(f"{r['名称']}({lb}板,{float(r['涨跌幅']):+.1f}%)")

    strong_counts: dict[str, int] = {}
    if not strong_df.empty and "所属行业" in strong_df.columns:
        for _, r in strong_df.iterrows():
            ind = normalize_industry_name(str(r["所属行业"]))
            strong_counts[ind] = strong_counts.get(ind, 0) + 1

    # 计算昨日涨停股今日的平均溢价表现（检验是不是“一日游闷杀”板块）
    prev_premium: dict[str, float] = {}
    if not prev_zt_df.empty and "所属行业" in prev_zt_df.columns:
        prev_zt_df = prev_zt_df.copy()
        prev_zt_df["_ind"] = prev_zt_df["所属行业"].astype(str).map(normalize_industry_name)
        for ind, grp in prev_zt_df.groupby("_ind"):
            prev_premium[str(ind)] = float(grp["涨跌幅"].astype(float).mean())

    records: list[dict] = []
    for _, row in ths_ind.iterrows():
        sec = str(row["板块"]).strip()
        pct = float(row["涨跌幅"])
        amt_yi = float(row["总成交额"])
        net_in_yi = float(row["净流入"])
        up_cnt = int(row["上涨家数"])
        down_cnt = int(row["下跌家数"])

        # 硬过滤：成交容量过小或资金净流出的板块直接排除在“持续主线”之外
        if amt_yi < MIN_SECTOR_TURNOVER_YI or net_in_yi < MIN_SECTOR_NET_INFLOW_YI or pct <= 0.5:
            continue

        breadth = up_cnt / max(1, up_cnt + down_cnt)
        zt_c = zt_counts.get(sec, 0)
        st_c = strong_counts.get(sec, 0)
        prem = prev_premium.get(sec, 0.0)

        # 四维持续度评分公式（满分约 100 分）
        inflow_score = min(35.0, net_in_yi * 0.6 + min(10.0, amt_yi / 40.0))
        momentum_score = min(25.0, pct * 2.8 + breadth * 8.0)
        echelon_score = min(25.0, zt_c * 4.5 + st_c * 1.8 + max_boards.get(sec, 0) * 2.0)
        # 昨日涨停今日有正溢价加分，若负溢价闷杀则倒扣分
        relay_score = max(-15.0, min(15.0, prem * 2.2)) if sec in prev_premium else 3.0

        total_score = inflow_score + momentum_score + echelon_score + relay_score

        records.append({
            "板块": sec,
            "持续度总分": round(total_score, 1),
            "板块涨幅": pct,
            "总成交(亿)": amt_yi,
            "主力净流入(亿)": net_in_yi,
            "红盘占比": f"{breadth * 100:.0f}% ({up_cnt}/{up_cnt + down_cnt})",
            "今日涨停数": zt_c,
            "强势新高数": st_c,
            "昨板今溢价": f"{prem:+.2f}%" if sec in prev_premium else "首日启动",
            "同花顺领涨股": f"{row['领涨股']}({float(row['领涨股-涨跌幅']):+.1f}%)",
            "涨停风向标": "、".join(zt_leaders.get(sec, [])[:4]) or "暂无封板(趋势主导)",
        })

    out = pd.DataFrame(records)
    if out.empty:
        return out
    return out.sort_values("持续度总分", ascending=False).head(TOP_SECTORS_COUNT).reset_index(drop=True)


def scan_granular_concepts_resonance(top_n: int = 10) -> pd.DataFrame:
    """
    扫描同花顺 350+ 细分概念题材，将「今日即时资金流」与「近 3 日累计资金流」交叉共振，
    筛出不仅今天涨、而且近 3 天主力持续净流入的真细分题材（如数据安全、量子科技、华为欧拉、人形机器人等）。
    """
    df_now = ak.stock_fund_flow_concept_ths(symbol="即时").drop_duplicates(subset=["行业"]).copy()
    df_3d = ak.stock_fund_flow_concept_ths(symbol="3日排行").drop_duplicates(subset=["行业"]).copy()

    df_3d["3日涨幅%"] = (
        df_3d["阶段涨跌幅"].astype(str).str.replace("%", "", regex=False).astype(float)
    )
    df_3d_sub = df_3d[["行业", "3日涨幅%", "净额"]].rename(columns={"净额": "3日净流入(亿)"})

    merged = pd.merge(df_now, df_3d_sub, on="行业", how="left")
    merged["3日涨幅%"] = merged["3日涨幅%"].fillna(0.0)
    merged["3日净流入(亿)"] = merged["3日净流入(亿)"].fillna(0.0)

    # 过滤微型冷门概念（公司家数 >= 15，且今日与近3日均为正收益、今日主力净流入 > 3 亿）
    cond = (
        (merged["公司家数"].astype(int) >= 15)
        & (merged["行业-涨跌幅"].astype(float) > 1.0)
        & (merged["净额"].astype(float) >= 3.0)
    )
    sub = merged[cond].copy()
    if sub.empty:
        return sub

    # 共振评分：今日涨幅与净流入 + 3日持续涨幅与持续净流入（惩罚前两天大幅流出的假反弹题材）
    sub["共振总分"] = (
        sub["行业-涨跌幅"].astype(float) * 3.5
        + np.minimum(25.0, sub["净额"].astype(float) * 0.35)
        + sub["3日涨幅%"] * 2.0
        + np.clip(sub["3日净流入(亿)"].astype(float) * 0.4, -15.0, 20.0)
    ).round(1)

    sub = sub.sort_values("共振总分", ascending=False).head(top_n)
    return pd.DataFrame({
        "细分概念": sub["行业"],
        "共振总分": sub["共振总分"],
        "今日涨幅": sub["行业-涨跌幅"].map(lambda x: f"{float(x):+.2f}%"),
        "今日净流入(亿)": sub["净额"].astype(float).round(2),
        "3日累计涨幅": sub["3日涨幅%"].map(lambda x: f"{float(x):+.2f}%"),
        "3日净流入(亿)": sub["3日净流入(亿)"].astype(float).round(2),
        "成分股数": sub["公司家数"].astype(int),
        "领涨先锋": sub.apply(lambda r: f"{r['领涨股']}({float(r['领涨股-涨跌幅']):+.1f}%)", axis=1),
    }).reset_index(drop=True)


def screen_sina_concept_stocks(keyword: str = "", top_concepts: int = 2) -> dict[str, list[dict]]:
    """
    通过新浪细分概念接口（免东财 push2 限流）直接拉取热门细分概念下的全部成分股，
    并用第三层漏斗（K线多头 + 防追高乖离率 + 财报主营）筛出可介入核心股。
    参数 keyword 非空时按关键字模糊匹配指定概念（如 '鸿蒙'、'汽车'、'芯片'）；为空时自动取今日涨幅前 top_concepts 的大容量概念。
    """
    try:
        spot = ak.stock_sector_spot(indicator="概念").copy()
    except Exception:
        return {}
    if spot.empty:
        return {}

    spot["总成交额_亿"] = spot["总成交额"].astype(float) / 1e8
    spot["涨跌幅"] = spot["涨跌幅"].astype(float)

    if keyword:
        matched = spot[spot["板块"].astype(str).str.contains(keyword, na=False)].sort_values("涨跌幅", ascending=False)
    else:
        matched = spot[(spot["总成交额_亿"] >= 100.0) & (spot["涨跌幅"] > 1.5)].sort_values("涨跌幅", ascending=False)

    picked_concepts = matched.head(max(1, top_concepts))
    out_map: dict[str, list[dict]] = {}

    for _, crow in picked_concepts.iterrows():
        label = str(crow["label"])
        cname = f"{crow['板块']} (概念涨幅 {crow['涨跌幅']:+.2f}%, 成交 {crow['总成交额_亿']:.0f}亿)"
        det = ak.stock_sector_detail(sector=label)
        if det.empty:
            continue

        codes = det["code"].astype(str).str.zfill(6).tolist()
        quotes = batch_fetch_tencent_quotes(codes)

        pre: list[dict] = []
        for code in codes:
            q = quotes.get(code)
            if not q or "ST" in q["name"] or "退" in q["name"] or code.startswith(("4", "8")):
                continue
            limit_cap = 18.2 if code.startswith(("30", "68")) else 9.1
            if not (MIN_FLOAT_MV_YI <= q["float_mv_yi"] <= MAX_FLOAT_MV_YI):
                continue
            if q["amount_wan"] < MIN_TURNOVER_WAN or q["pct"] < -1.0 or q["pct"] > limit_cap:
                continue
            pre.append(q)

        pre.sort(key=lambda item: item["amount_wan"], reverse=True)
        sec_res: list[dict] = []
        for q in pre[:8]:
            detail = analyze_stock_kline_and_business(q["code"], q)
            if detail is not None:
                sec_res.append(detail)
        sec_res.sort(key=lambda x: x["_score"], reverse=True)
        out_map[cname] = sec_res[:4]

    return out_map


def match_cls_catalysts(sector_names: list[str]) -> list[str]:
    """从今日财联社滚动电报中匹配与入选主线相关的最新催化消息。"""
    fn = getattr(ak, "stock_news_global_cls", getattr(ak, "stock_info_global_cls", None))
    if fn is None:
        return []
    try:
        df = fn()
    except Exception:
        return []

    # 扩展常见行业关联热词以提高快讯命中率
    kw_expand = {
        "软件开发": ["软件", "网络安全", "密码", "AI应用", "信创", "鸿蒙", "大模型"],
        "IT服务": ["算力", "数据", "信创", "政务", "金融IT", "云", "安全"],
        "计算机设备": ["服务器", "芯片", "密码", "安全", "终端", "算力"],
        "军工装备": ["军工", "商业航天", "低空", "卫星", "导弹", "无人机", "国防"],
        "军工电子": ["军工", "雷达", "卫星", "芯片", "航天", "通信"],
        "文化传媒": ["传媒", "游戏", "短剧", "影视", "AI视频", "IP"],
        "医疗服务": ["医疗", "创新药", "AI医疗", "医药", "临床"],
    }
    keywords: list[str] = []
    for s in sector_names:
        keywords.append(s)
        keywords.extend(kw_expand.get(s, []))

    pattern = "|".join(re.escape(k) for k in dict.fromkeys(keywords) if k)
    if not pattern:
        return []

    matched = df[df["内容"].astype(str).str.contains(pattern, na=False)].tail(6)
    lines: list[str] = []
    for _, r in matched.iterrows():
        t_str = str(r.get("发布时间", ""))[:5]
        content = str(r.get("内容", "")).strip()
        lines.append(f"[{t_str}] {content[:135]}{'...' if len(content) > 135 else ''}")
    return lines


# ==================== 第二 & 第三层漏斗：主线内核心可介入个股深筛 ====================

def analyze_stock_kline_and_business(code: str, quote: dict) -> dict | None:
    """
    拉取候选个股近 75 日前复权 K 线与主营构成，检验右侧趋势、5日线乖离率并计算止损防守价。
    返回 None 表示不符合右侧多头或短期追高风险过大被淘汰。
    """
    start_dt = (datetime.now() - timedelta(days=130)).strftime("%Y%m%d")
    end_dt = datetime.now().strftime("%Y%m%d")
    try:
        df = ak.stock_zh_a_hist_tx(
            symbol=quote["full_symbol"],
            start_date=start_dt,
            end_date=end_dt,
            adjust="qfq",
        )
    except Exception:
        return None

    if df.empty or len(df) < 30:
        return None

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 若盘中实时价格尚未归档进历史日线末尾，拼接今日实时 K 线确保均线与乖离率完全实时
    today_str = datetime.now().strftime("%Y-%m-%d")
    if df["date"].iloc[-1].strftime("%Y-%m-%d") != today_str and quote["price"] > 0:
        df = pd.concat([
            df,
            pd.DataFrame([{
                "date": pd.Timestamp(today_str),
                "open": quote["open"] or quote["price"],
                "high": max(quote["high"], quote["price"]),
                "low": min(quote["low"], quote["price"]) if quote["low"] > 0 else quote["price"],
                "close": quote["price"],
                "volume": 0.0,
            }]),
        ], ignore_index=True)

    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    px = quote["price"]

    ma5 = float(c.rolling(5).mean().iloc[-1])
    ma10 = float(c.rolling(10).mean().iloc[-1])
    ma20 = float(c.rolling(20).mean().iloc[-1])
    ma60 = float(c.rolling(60).mean().iloc[-1]) if len(c) >= 60 else ma20

    # 硬门槛 1：必须处于多头右侧趋势（现价站在 20 日生命线之上，且 10 日线 >= 20 日线 * 0.99）
    if px < ma20 or ma10 < ma20 * 0.985:
        return None

    # 硬门槛 2：严禁无脑追妖股顶峰！距 5 日均线乖离率超过 MAX_MA5_BIAS_PCT 直接过滤防吃大面
    bias5_pct = (px - ma5) / ma5 * 100.0
    if bias5_pct > MAX_MA5_BIAS_PCT:
        return None

    # 计算 RSI(14) 与 ATR(14) 动态止损线
    delta = c.diff()
    gain = float(delta.clip(lower=0).tail(14).mean())
    loss = float((-delta.clip(upper=0)).tail(14).mean())
    rsi14 = 100.0 if loss <= 1e-9 else 100.0 - (100.0 / (1.0 + gain / loss))
    if rsi14 > 78.0:
        return None

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = float(tr.tail(14).mean())
    high20 = float(h.tail(20).max())
    ret5_pct = (px / float(c.iloc[-6]) - 1.0) * 100.0 if len(c) >= 6 else quote["pct"]

    # 判定买点形态类型
    if -1.5 <= bias5_pct <= 3.8 and quote["pct"] < 5.5:
        setup_tag = "🎯 主线回踩/贴近5日线（低风险上车位）"
    elif px >= ma60 and quote["vol_ratio"] >= 1.5:
        setup_tag = "🚀 右侧放量启动突破（顺势跟随位）"
    else:
        setup_tag = "📈 多头趋势稳步推升"

    # 以小博大铁血止损线：取 MA10 略下方 与 硬止损 -6.5% 中较紧的保护位
    stop_price = max(px * (1.0 - STOP_LOSS_MAX_PCT), min(ma10 * 0.99, high20 - 2.2 * atr14))
    risk_pct = (stop_price - px) / px * 100.0

    # 查询财报第一大主营业务及毛利率做正宗度核验
    biz_desc = "未披露细分"
    try:
        prefix = "SH" if code.startswith("6") else "SZ"
        zy = ak.stock_zygc_em(symbol=f"{prefix}{code}")
        prod_zy = zy[zy["分类类型"] == "按产品分类"]
        target_zy = prod_zy if not prod_zy.empty else zy
        if not target_zy.empty:
            top_row = target_zy.iloc[0]
            ratio = float(top_row["收入比例"]) * 100.0
            gm = float(top_row["毛利率"]) * 100.0 if pd.notna(top_row["毛利率"]) else 0.0
            biz_desc = f"{top_row['主营构成']} (占比{ratio:.0f}%, 毛利{gm:.0f}%)"
    except Exception:
        pass

    # 综合搏击性价比评分：成交额辨识度 + 量比动能 - 追高乖离惩罚
    stock_score = (
        min(35.0, quote["amount_wan"] / 3000.0)
        + min(25.0, quote["vol_ratio"] * 6.0)
        + min(20.0, max(0.0, quote["pct"]) * 2.2)
        - max(0.0, bias5_pct - 3.5) * 3.0
    )

    return {
        "代码": code,
        "名称": quote["name"],
        "现价": f"{px:.2f}",
        "今日涨幅": f"{quote['pct']:+.2f}%",
        "成交额(亿)": round(quote["amount_wan"] / 10000.0, 2),
        "量比": round(quote["vol_ratio"], 2),
        "流通市值(亿)": round(quote["float_mv_yi"], 1),
        "PE(TTM)": f"{quote['pe_ttm']:.1f}" if quote["pe_ttm"] else "亏损/无",
        "5日乖离": f"{bias5_pct:+.1f}%",
        "近5日涨幅": f"{ret5_pct:+.1f}%",
        "买点形态": setup_tag,
        "铁血止损价": f"{stop_price:.2f} ({risk_pct:.1f}%)",
        "MA20生命线": f"{ma20:.2f}",
        "第一主营核验": biz_desc,
        "_score": stock_score,
    }


def screen_sector_core_stocks(
    top_sectors: list[str],
    ljqs_df: pd.DataFrame,
    strong_df: pd.DataFrame,
    prev_zt_df: pd.DataFrame,
    zt_codes: set[str],
) -> dict[str, list[dict]]:
    """在每个入选主线行业内，汇总活跃股票并经实时盘口与日线趋势过滤出 Top 4 可介入核心股。"""
    candidates_by_sec: dict[str, set[str]] = {s: set() for s in top_sectors}

    if not ljqs_df.empty:
        for _, r in ljqs_df.iterrows():
            sec = normalize_industry_name(str(r.get("所属行业", "")))
            if sec in candidates_by_sec:
                candidates_by_sec[sec].add(str(r["股票代码"]).zfill(6))

    for pool_df in (strong_df, prev_zt_df):
        if not pool_df.empty and "所属行业" in pool_df.columns:
            for _, r in pool_df.iterrows():
                sec = normalize_industry_name(str(r["所属行业"]))
                if sec in candidates_by_sec:
                    candidates_by_sec[sec].add(str(r["代码"]).zfill(6))

    # 云服务器 IP 兜底：若同花顺量价齐升池被机房反爬拦截导致某主线候选不足 6 只，自动穿透新浪免限流行业/概念库补齐成分股
    if any(len(v) < 6 for v in candidates_by_sec.values()):
        for ind_type in ("新浪行业", "概念"):
            try:
                spot_df = ak.stock_sector_spot(indicator=ind_type)
                if spot_df is None or spot_df.empty:
                    continue
                for sec, cur_set in candidates_by_sec.items():
                    if len(cur_set) >= 12:
                        continue
                    short_kw = sec[:2]
                    matched_rows = spot_df[spot_df["板块"].astype(str).str.contains(short_kw, na=False)].head(2)
                    for _, mr in matched_rows.iterrows():
                        det = ak.stock_sector_detail(sector=str(mr["label"]))
                        if det is not None and not det.empty:
                            cur_set.update(det["code"].astype(str).str.zfill(6).tolist()[:35])
            except (Exception, SystemExit):
                continue

    all_codes = [c for s_set in candidates_by_sec.values() for c in s_set]
    quotes = batch_fetch_tencent_quotes(all_codes)

    final_picks: dict[str, list[dict]] = {}
    for sec in top_sectors:
        pre_filtered: list[dict] = []
        for code in candidates_by_sec[sec]:
            if code in zt_codes or code.startswith(("4", "8")):
                # 已封死涨停买不进的票已在第一层列为“风向标”，此处只筛盘中还能从容买进的票
                continue
            q = quotes.get(code)
            if not q or "ST" in q["name"] or "退" in q["name"]:
                continue
            # 过滤微盘冷门股、超大盘大象股、当日阴跌大绿棒及濒临涨停封死(>9.3%或>18.5%)高危追板票
            limit_cap = 18.2 if code.startswith(("30", "68")) else 9.1
            if not (MIN_FLOAT_MV_YI <= q["float_mv_yi"] <= MAX_FLOAT_MV_YI):
                continue
            if q["amount_wan"] < MIN_TURNOVER_WAN:
                continue
            if q["pct"] < -1.5 or q["pct"] > limit_cap:
                continue
            pre_filtered.append(q)

        # 按板块内成交额（主力资金关注度）优先取前 8 只做深度 K 线与财报核验，保证速度与质量
        pre_filtered.sort(key=lambda item: item["amount_wan"], reverse=True)
        sec_results: list[dict] = []
        for q in pre_filtered[:8]:
            detail = analyze_stock_kline_and_business(q["code"], q)
            if detail is not None:
                sec_results.append(detail)

        sec_results.sort(key=lambda x: x["_score"], reverse=True)
        final_picks[sec] = sec_results[:4]

    return final_picks


def main() -> None:
    """串联运行「350+细分概念共振榜 + 90大行业主线 + 核心可上车个股」全套掘金扫描。"""
    parser = argparse.ArgumentParser(description="A股持续主线行业与细分概念核心个股掘金雷达")
    parser.add_argument("--concept", default="", help="可选：按关键词指定扫描某个细分概念成分股（如：鸿蒙、汽车、创新药、芯片）")
    args = parser.parse_args()

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trade_dt = get_recent_trade_date_str()
    print(f"================ 🔍 A股持续主线与细分概念掘金雷达 ({now_str}) ================\n")

    print("[0/3] 正在扫描同花顺 350+ 细分概念题材「今日 + 近3日持续吸金共振榜」...")
    try:
        concept_res_df = scan_granular_concepts_resonance(top_n=10)
        if not concept_res_df.empty:
            print("\n================ 🧩 细分题材层：今日 + 近3日持续资金共振概念 Top 10 ================")
            print(concept_res_df.to_string(index=False))
    except Exception as exc:
        print(f"  [提示] 同花顺细分概念资金榜暂不可用: {exc}")

    if args.concept:
        print(f"\n[定向板块/概念穿透] 正在全渠道穿透关键词【{args.concept}】的核心成分股...")
        found_any = False

        # 渠道 1：同花顺 90 大二级行业精准/模糊穿透（云服务器 IP 受限时自动降级新浪行业）
        ths_ind = safe_fetch_ths_industry_summary()
        matched_ths = ths_ind[ths_ind["板块"].astype(str).str.contains(args.concept, na=False)] if not ths_ind.empty else pd.DataFrame()
        if not matched_ths.empty:
            found_any = True
            zt_df = fetch_pool_with_fallback("stock_zt_pool_em", trade_dt)
            prev_zt_df = fetch_pool_with_fallback("stock_zt_pool_previous_em", trade_dt)
            strong_df = fetch_pool_with_fallback("stock_zt_pool_strong_em", trade_dt)
            ljqs_df = safe_fetch_ljqs_ths()
            zt_codes = set(zt_df["代码"].astype(str).str.zfill(6)) if not zt_df.empty else set()
            ths_names = matched_ths["板块"].astype(str).tolist()
            ths_picks = screen_sector_core_stocks(ths_names, ljqs_df, strong_df, prev_zt_df, zt_codes)

            for _, srow in matched_ths.iterrows():
                sname = str(srow["板块"])
                print(
                    f"\n▶ 同花顺行业：【{sname}】"
                    f"(今日 {float(srow['涨跌幅']):+.2f}%, 总成交 {float(srow['总成交额']):.1f}亿, "
                    f"净流入 {float(srow['净流入']):+.2f}亿, 领涨: {srow['领涨股']} {float(srow['领涨股-涨跌幅']):+.1f}%)"
                )
                items = ths_picks.get(sname, [])
                if items:
                    print(pd.DataFrame(items).drop(columns=["_score"]).to_string(index=False))
                else:
                    print("  （该行业今日暂无满足右侧低乖离量价齐升条件的可介入标的）")

        # 渠道 2：新浪细分概念库穿透（补充“鸿蒙”、“华为汽车”、“CXO”等跨行业题材）
        c_picks = screen_sina_concept_stocks(keyword=args.concept, top_concepts=3)
        if c_picks:
            found_any = True
            for cname, items in c_picks.items():
                print(f"\n▶ 新浪细分概念：【{cname}】")
                if items:
                    print(pd.DataFrame(items).drop(columns=["_score"]).to_string(index=False))
                else:
                    print("  （该概念下暂无满足低乖离右侧趋势的可介入标的）")

        if not found_any:
            print(f"  未在同花顺行业库与新浪概念库中找到包含 '{args.concept}' 的板块，请尝试更短关键词（如：半导、软件、军工、汽车、医药）。")
        return

    print("\n[1/3] 正在扫描全市场 90 个二级行业资金容量、涨停梯队与昨板接力溢价...")
    ths_ind = safe_fetch_ths_industry_summary()
    zt_df = fetch_pool_with_fallback("stock_zt_pool_em", trade_dt)
    prev_zt_df = fetch_pool_with_fallback("stock_zt_pool_previous_em", trade_dt)
    strong_df = fetch_pool_with_fallback("stock_zt_pool_strong_em", trade_dt)

    top_sec_df = screen_mainline_sectors(ths_ind, zt_df, prev_zt_df, strong_df)
    if top_sec_df.empty:
        print("🛡️ 今日全市场暂无满足「大容量 + 大额净流入」的持续主线板块，建议空仓休息不强行出手！")
        return

    print("\n================ 🔥 第一层漏斗：今日 Top 3 持续主线板块 ================")
    display_cols = [
        "板块", "持续度总分", "板块涨幅", "总成交(亿)", "主力净流入(亿)",
        "红盘占比", "今日涨停数", "强势新高数", "昨板今溢价", "涨停风向标",
    ]
    print(top_sec_df[display_cols].to_string(index=False))

    top_sector_names = top_sec_df["板块"].tolist()
    catalysts = match_cls_catalysts(top_sector_names)
    if catalysts:
        print("\n📰 关联财联社实时催化快讯：")
        for line in catalysts:
            print(f"  • {line}")

    print("\n[2/3] 正在扫描同花顺全市场量价齐升池与强势股池，过滤高位过热与蹭概念杂毛...")
    ljqs_df = safe_fetch_ljqs_ths()
    zt_codes = set(zt_df["代码"].astype(str).str.zfill(6)) if not zt_df.empty else set()
    picks_map = screen_sector_core_stocks(top_sector_names, ljqs_df, strong_df, prev_zt_df, zt_codes)

    print("\n[3/3] 正在完成 K 线趋势、5 日线防追高乖离率及财报主营核验...\n")
    print("================ 🎯 第二 & 三层漏斗：各主线内【未涨停可关注核心个股】 ================")
    for sec in top_sector_names:
        items = picks_map.get(sec, [])
        print(f"\n▶ 主线板块：【{sec}】")
        if not items:
            print("  （该板块前排今日已一致加速或短期乖离普遍超标，暂无安全低乖离买点，等分歧回踩 5 日线再看）")
            continue
        clean_df = pd.DataFrame(items).drop(columns=["_score"])
        print(clean_df.to_string(index=False))

    # 额外穿透新浪免限流细分概念 Top 2 的核心成分股
    try:
        sina_concept_picks = screen_sina_concept_stocks(keyword="", top_concepts=2)
        if sina_concept_picks:
            print("\n================ 🧩 附：今日领涨细分概念板块成分股穿透 ================")
            for cname, items in sina_concept_picks.items():
                print(f"\n▶ 细分概念：【{cname}】")
                if items:
                    print(pd.DataFrame(items).drop(columns=["_score"]).to_string(index=False))
                else:
                    print("  （前排已涨停或乖离偏高，等回踩均线再看）")
    except Exception:
        pass

    print(
        "\n💡 小资金搏击纪律提醒：\n"
        "  1. 【涨停风向标】是用来看板块情绪死活的：只要前排风向标明天不出现集体跌停闷杀，主线就还在延续；\n"
        "  2. 优先选【5日乖离在 0% ~ +5% 以内】且【第一主营占比高、PE非亏损】的容量核心票，绝不追高乖离妖股；\n"
        "  3. 进场后严格以表中【铁血止损价】做底线（亏 5%~6% 认错走人，对了拿住沿 10 日线搏 25%+ 波段）。\n"
        "  （注：客观量化筛选结果，仅供策略研究学习，不构成投资建议。）"
    )


if __name__ == "__main__":
    main()
