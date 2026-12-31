"""
投研与量化原子工具箱（OpenAI Function Calling 标准工具注册表）。
职责：
  1. 将项目内全部量化算法（v2.0 自适应做T、全市场双盈利小市值选股、持续主线板块掘金）与纯净原文向量库封装为原子工具；
  2. 内置毫秒级【中文证券简称 / 拼音缩写 ➔ 精确 6 位证券代码】反查器（优先查个人持仓，再查腾讯官方证券检索接口），彻底杜绝大模型猜错代码；
  3. 对耗时 >10 秒的全市场扫描工具自动触发 `progress_callback` 即时反馈，避免手机端无响应等待。
"""

from __future__ import annotations

import json
import re
from typing import Callable
import requests

from core.config import Settings, get_logger
from core.embedding import EmbeddingClient
from core.storage.news_db import NewsRepository

logger = get_logger("agents.assistant.tools")

_SIX_DIGIT_RE = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def resolve_security_code(query: str, repo: NewsRepository | None = None) -> str:
    """
    将用户输入的 6 位代码、中文股票/ETF 简称（如“星宸科技”、“通信ETF”）或拼音缩写解析为精确的 6 位证券代码。
    解析优先级：1) 字符串内含 6 位数字代码 -> 2) 本地持仓表名称匹配 -> 3) 腾讯官方证券智能检索框接口（<30ms）。
    """
    q = (query or "").strip()
    if not q:
        raise ValueError("证券代码或名称不能为空")

    m = _SIX_DIGIT_RE.search(q)
    if m:
        return m.group(1)

    if repo is not None:
        for h in repo.list_holdings():
            h_name = (h.get("name") or "").strip()
            if h_name and (q.lower() in h_name.lower() or h_name.lower() in q.lower()):
                return str(h["code"]).zfill(6)

    # 调用腾讯财经官方搜索建议接口（支持 A 股、场内 ETF、可转债的中文名与拼音首字母）
    resp = requests.get(
        "https://smartbox.gtimg.cn/s3/",
        params={"v": "2", "t": "all", "q": q},
        timeout=5,
    )
    raw = resp.text.strip()
    # 返回格式示例: v_hint="sz~301536~星宸科技~xckj~GP-A^sh~515880~通信ETF国泰~txetfgt~ETF"
    if '"' in raw:
        body = raw.split('"', 1)[1].rsplit('"', 1)[0]
        # 优先挑选 A 股(GP-A)与场内基金(ETF/FJ/LOF)及可转债(ZQ)，过滤港美股干扰
        fallback_code = ""
        for item in body.split("^"):
            parts = item.split("~")
            if len(parts) < 3:
                continue
            mkt, code_raw = parts[0].lower(), parts[1].strip()
            kind = parts[4].upper() if len(parts) >= 5 else ""
            if mkt in ("sh", "sz", "bj") and len(code_raw) == 6 and code_raw.isdigit():
                if not fallback_code:
                    fallback_code = code_raw
                if any(tag in kind for tag in ("GP", "ETF", "FJ", "LOF", "ZQ")):
                    return code_raw
        if fallback_code:
            return fallback_code

    raise ValueError(f"未能识别证券名称 '{q}' 对应的 A 股/ETF 代码，请附带 6 位代码重试。")


# ==================== OpenAI Function Calling 工具 JSON Schema 定义 ====================

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_intraday_t0_plan",
            "description": (
                "查询单只 A 股、场内 ETF 或可转债的实时盘口现价、分时黄线(VWAP)乖离率、均线趋势、"
                "近36小时关联新闻催化，以及 v2.0 自适应日内做 T 高抛低吸五档网格价格与建议机动仓位。"
                "当用户发送股票代码/名称、询问怎么做T、能不能买/卖/低吸/高抛、看实时行情时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol_or_name": {
                        "type": "string",
                        "description": "6位证券代码或中文简称（如 '301536'、'星宸科技'、'515880'、'通信ETF'），若用户说中文名请原样传入不要猜测代码。",
                    },
                    "shares": {
                        "type": "integer",
                        "description": "可选：用户指定的底仓股数/份数；未指定时工具会自动读取其持仓表或使用默认值。",
                    },
                },
                "required": ["symbol_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_portfolio_overview",
            "description": "查询用户当前录入的全部个人持仓股票/ETF，汇总实时总市值、累计浮盈亏、每只持仓的 v2.0 做 T 高低位及最新个股资讯排雷。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_portfolio_holding",
            "description": "新增、修改或删除（清仓）用户的个人持仓记录。当用户表达买入、加仓、更新持仓数量/成本价，或清仓/删除某只股票/ETF时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upsert", "remove"],
                        "description": "'upsert' 表示新增或更新持仓；'remove' 表示清仓移除该持仓。",
                    },
                    "symbol_or_name": {
                        "type": "string",
                        "description": "6位证券代码或中文名称（如 '301536'、'天赐材料'、'通信ETF'）。",
                    },
                    "shares": {
                        "type": "integer",
                        "description": "持仓总股数或总份数（action='upsert' 时填写，默认 1000）。",
                    },
                    "cost_price": {
                        "type": "number",
                        "description": "持仓成本单价（元），用户未提及时传 0。",
                    },
                },
                "required": ["action", "symbol_or_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_raw_news_and_reports",
            "description": (
                "使用 BAAI/bge-m3 AI 语义向量引擎从本地知识库检索一手原始【券商行业深度研报 / 追风交易台外资研报段落(含PDF链接)】与【7×24 历史财经电报原文】。"
                "当用户询问某个板块/行业/宏观话题/个股近期逻辑、研报观点、催化消息或排雷资讯时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "语义检索问题或核心主题词（如 '消费复苏与社零数据'、'星宸科技 301536 端侧AI芯片'、'高盛 铜价 小金属'）。",
                    },
                    "since_hours": {
                        "type": "integer",
                        "description": "可选：仅限最近 N 小时内发布的资讯（例如查最新2天动态传 48；查90天深度研报库不传此参数）。",
                    },
                    "depth_limit": {
                        "type": "integer",
                        "description": "返回深度研报/长文最大篇数（默认 3，最多 6）。",
                    },
                    "flash_limit": {
                        "type": "integer",
                        "description": "返回 7×24 电报最大条数（默认 8，最多 12）。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recent_telegraphs",
            "description": "查看本地库最近 24 小时已过筛的 7×24 重点财经快讯列表，或现场强制触发一次四源最新快讯采集与定级刷新。",
            "parameters": {
                "type": "object",
                "properties": {
                    "force_refresh": {
                        "type": "boolean",
                        "description": "是否现场重新拉取财联社/华尔街见闻/同花顺/富途最新电报并过筛（仅当用户明确要求'刷新快讯/抓最新快讯'时传 true，默认 false）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_smallcap_screener",
            "description": "运行策略⑥：全 A 股 ~3,950 只非 ST 股票扫描，筛选总市值最小且通过【最新年报+最新季报双重扣非盈利排雷】的标的及所属行业概念（附带1/4月财报季择时提醒）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "返回的入选股票数量（默认 6，范围 1~15）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_mainline_screener",
            "description": "运行 A 股持续主线板块与右侧低乖离核心股掘金雷达：识别全市场大容量主力净流入的 Top 3 持续主线板块（或定向穿透指定概念关键词）并筛出未涨停可介入核心股与止损位。",
            "parameters": {
                "type": "object",
                "properties": {
                    "concept_keyword": {
                        "type": "string",
                        "description": "可选：定向穿透的细分行业或概念关键词（如 '半导体'、'创新药'、'机器人'）；留空则自动扫描今日全市场 Top 3 最强主线板块。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_knowledge_base_status",
            "description": "查询本地 SQLite 深度研报库篇数（含追风交易台外资研报数）、7×24 快讯库条数、BAAI/bge-m3 语义向量覆盖进度及当前快慢双模型路由配置状态。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class AssistantToolkit:
    """
    绑定共享 `Settings`、`NewsRepository` 与 `EmbeddingClient` 的原子工具执行器。
    """

    def __init__(self, settings: Settings, repo: NewsRepository) -> None:
        self.settings = settings
        self.repo = repo
        self.embed_client = EmbeddingClient(settings)

    def execute(
        self,
        tool_name: str,
        arguments: dict,
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> str:
        """分发执行单个工具调用并统一返回紧凑 JSON 字符串结果（捕获工具异常避免中断 Agent 推理循环）。"""
        try:
            if tool_name == "get_intraday_t0_plan":
                res = self._tool_intraday_t0(
                    symbol_or_name=str(arguments.get("symbol_or_name") or ""),
                    explicit_shares=arguments.get("shares"),
                )
            elif tool_name == "get_portfolio_overview":
                res = self._tool_portfolio_overview()
            elif tool_name == "manage_portfolio_holding":
                res = self._tool_manage_holding(
                    action=str(arguments.get("action") or "upsert"),
                    symbol_or_name=str(arguments.get("symbol_or_name") or ""),
                    shares=int(arguments.get("shares") or 1000),
                    cost_price=float(arguments.get("cost_price") or 0.0),
                )
            elif tool_name == "search_raw_news_and_reports":
                res = self._tool_search_raw_news(
                    query=str(arguments.get("query") or ""),
                    since_hours=arguments.get("since_hours"),
                    depth_limit=int(arguments.get("depth_limit") or 3),
                    flash_limit=int(arguments.get("flash_limit") or 8),
                )
            elif tool_name == "get_recent_telegraphs":
                force_ref = bool(arguments.get("force_refresh", False))
                if force_ref and progress_callback:
                    progress_callback("⏳ 正在并发拉取四源最新电报并执行前置向量去重与门卫过筛，请稍候...")
                res = self._tool_recent_telegraphs(force_refresh=force_ref)
            elif tool_name == "run_smallcap_screener":
                top_n = max(1, min(15, int(arguments.get("top_n") or 6)))
                if progress_callback:
                    progress_callback(f"⏳ 正在扫描全 A 股 ~3,950 只股票并核验年报+最新季报双重排雷（Top {top_n}），约需 15~25 秒...")
                res = self._tool_smallcap_screener(top_n=top_n)
            elif tool_name == "run_mainline_screener":
                kw = str(arguments.get("concept_keyword") or "").strip()
                if progress_callback:
                    tip = f"⏳ 正在定向穿透【{kw}】板块及核心低乖离成分股..." if kw else "⏳ 正在扫描全市场 Top 3 持续主线板块与核心可介入个股，约需 15~25 秒..."
                    progress_callback(tip)
                res = self._tool_mainline_screener(concept_keyword=kw)
            elif tool_name == "get_knowledge_base_status":
                res = self._tool_kb_status()
            else:
                res = {"error": f"未知工具名称: {tool_name}"}
        except (Exception, SystemExit) as exc:
            # 额外捕获 SystemExit：防止 AKShare 等第三方抓取库在反爬失败时直接调用 exit() 杀死 Agent 线程池
            logger.warning("工具 %s 执行异常或被底层库中断: %s", tool_name, exc)
            res = {"error": f"工具执行异常: {exc}"}

        return json.dumps(res, ensure_ascii=False)

    def _tool_intraday_t0(self, symbol_or_name: str, explicit_shares: int | None) -> dict:
        from quant.intraday_t0_helper import (
            calc_a_share_t0_fee,
            calc_cdp_atr_grid,
            fmt_px,
            to_full_symbol,
        )

        code = resolve_security_code(symbol_or_name, self.repo)
        saved_shares = None
        saved_cost = 0.0
        for h in self.repo.list_holdings():
            if h["code"] == code:
                saved_shares = int(h["shares"])
                saved_cost = float(h["cost_price"] or 0.0)
                break

        grid = calc_cdp_atr_grid(to_full_symbol(code))
        q = grid["quote"]
        dec = grid["decimals"]
        anc = grid["anchor_px"]
        bc = grid["base_close"]

        default_shares = 10000 if grid["is_etf_bond"] and q["price"] < 2.0 else 1000
        total_shares = int(explicit_shares) if (explicit_shares and int(explicit_shares) > 0) else (saved_shares or default_shares)
        t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100

        vwap_bias = (q["price"] - q["vwap"]) / q["vwap"] * 100.0 if q["vwap"] > 0 else 0.0
        fee_est = calc_a_share_t0_fee(grid["sell_1"], anc, t_shares, grid["is_etf_bond"])
        expected_net = (grid["sell_1"] - anc) * t_shares - fee_est

        result = {
            "code": q["code"],
            "name": q["name"],
            "price_decimals": dec,
            "realtime_price": fmt_px(q["price"], dec),
            "pct_change": f"{q['pct']:+.2f}%",
            "open_price": fmt_px(q["open"], dec),
            "high_price": fmt_px(q["high"], dec),
            "low_price": fmt_px(q["low"], dec),
            "prev_close": fmt_px(bc, dec),
            "intraday_vwap": fmt_px(q["vwap"], dec),
            "vwap_bias_pct": f"{vwap_bias:+.2f}%",
            "vwap_trigger_threshold_pct": f"±{grid['vwap_trigger_pct']:.2f}%",
            "recent_median_intraday_amp_pct": f"{grid['recent_amp_pct']:.2f}%",
            "atr14_pct": f"{grid['atr_pct']:.2f}%",
            "ma5": fmt_px(grid["ma5"], dec),
            "ma20": fmt_px(grid["ma20"], dec),
            "trend_regime": (
                "多头趋势（网格已上倾：宜回踩低吸做正T为主，冲高拐头再卖防卖飞）"
                if grid["is_bull_trend"]
                else ("均线下弱势（网格已下倾：宜反抽优先倒T先卖降本，低吸严等止跌拐头）" if grid["is_bear_trend"] else "震荡箱体")
            ),
            "news_catalyst_36h": grid["news_catalyst"]["summary"],
            "base_shares": total_shares,
            "recommended_t0_shares": t_shares,
            "estimated_single_leg_net_profit_yuan": round(expected_net, 1),
            "anchor_mode": grid["anchor_mode"],
            "t0_grid": {
                "sell_2_strong_resistance": f"{fmt_px(grid['sell_2'], dec)} (较中轴 {(grid['sell_2']/anc-1)*100:+.2f}%)",
                "sell_1_regular_high": f"{fmt_px(grid['sell_1'], dec)} (较中轴 {(grid['sell_1']/anc-1)*100:+.2f}%)",
                "dynamic_center_pivot": fmt_px(grid["cdp"], dec),
                "buy_1_regular_low": f"{fmt_px(grid['buy_1'], dec)} (较中轴 {(grid['buy_1']/anc-1)*100:+.2f}%)",
                "buy_2_deep_support": f"{fmt_px(grid['buy_2'], dec)} (较中轴 {(grid['buy_2']/anc-1)*100:+.2f}%)",
            },
        }
        if saved_cost > 0:
            pnl_yuan = (q["price"] - saved_cost) * total_shares
            pnl_pct = (q["price"] / saved_cost - 1.0) * 100.0
            result["holding_cost"] = fmt_px(saved_cost, dec)
            result["holding_unrealized_pnl"] = f"{pnl_yuan:+.1f}元 ({pnl_pct:+.2f}%)"
        return result

    def _tool_portfolio_overview(self) -> dict:
        from quant.intraday_t0_helper import calc_cdp_atr_grid, fmt_px, to_full_symbol
        import akshare as ak

        holdings = self.repo.list_holdings()
        if not holdings:
            return {"holdings_count": 0, "message": "当前尚未录入任何持仓股票或 ETF。"}

        items: list[dict] = []
        total_mkt_val = 0.0
        total_pnl = 0.0
        has_cost = False

        for h in holdings:
            code = h["code"]
            shares = int(h["shares"])
            cost = float(h["cost_price"] or 0.0)
            grid = calc_cdp_atr_grid(to_full_symbol(code))
            q = grid["quote"]
            dec = grid["decimals"]
            mkt_val = q["price"] * shares
            total_mkt_val += mkt_val

            latest_news = ""
            try:
                ndf = ak.stock_news_em(symbol=code)
                if ndf is not None and not ndf.empty:
                    r0 = ndf.iloc[0]
                    latest_news = f"{str(r0.get('发布时间') or '')[:16]} {str(r0.get('新闻标题') or '').strip()}"
            except Exception:
                pass

            entry = {
                "code": code,
                "name": q["name"],
                "shares": shares,
                "price": fmt_px(q["price"], dec),
                "pct_change": f"{q['pct']:+.2f}%",
                "vwap": fmt_px(q["vwap"], dec),
                "market_value_yuan": round(mkt_val, 1),
                "t0_sell_1": fmt_px(grid["sell_1"], dec),
                "t0_center": fmt_px(grid["cdp"], dec),
                "t0_buy_1": fmt_px(grid["buy_1"], dec),
                "news_catalyst": grid["news_catalyst"]["summary"],
                "latest_stock_news": latest_news or "暂无最新个股资讯",
            }
            if cost > 0:
                has_cost = True
                pnl = (q["price"] - cost) * shares
                total_pnl += pnl
                entry["cost_price"] = fmt_px(cost, dec)
                entry["unrealized_pnl"] = f"{pnl:+.1f}元 ({(q['price']/cost-1)*100:+.2f}%)"
            items.append(entry)

        return {
            "holdings_count": len(items),
            "total_market_value_yuan": round(total_mkt_val, 1),
            "total_unrealized_pnl_yuan": round(total_pnl, 1) if has_cost else None,
            "holdings": items,
        }

    def _tool_manage_holding(
        self,
        action: str,
        symbol_or_name: str,
        shares: int,
        cost_price: float,
    ) -> dict:
        from quant.intraday_t0_helper import (
            fetch_realtime_quote_and_vwap,
            fmt_px,
            get_price_decimals,
            to_full_symbol,
        )

        code = resolve_security_code(symbol_or_name, self.repo)
        if action == "remove":
            removed = self.repo.remove_holding(code)
            return {
                "action": "remove",
                "code": code,
                "removed": removed,
                "message": f"已将 {code} 从持仓表中移除" if removed else f"持仓表中未找到 {code}",
            }

        full_sym = to_full_symbol(code)
        dec = get_price_decimals(full_sym)
        q = fetch_realtime_quote_and_vwap(full_sym)
        self.repo.upsert_holding(code, q["name"], shares, cost_price)
        return {
            "action": "upsert",
            "code": code,
            "name": q["name"],
            "shares": shares,
            "cost_price": fmt_px(cost_price, dec) if cost_price > 0 else "未设",
            "current_price": fmt_px(q["price"], dec),
            "pct_change": f"{q['pct']:+.2f}%",
        }

    def _tool_search_raw_news(
        self,
        query: str,
        since_hours: int | None,
        depth_limit: int,
        flash_limit: int,
    ) -> dict:
        d_lim = max(0, min(6, depth_limit))
        f_lim = max(0, min(12, flash_limit))
        hrs = int(since_hours) if (since_hours and int(since_hours) > 0) else None

        res = self.repo.search_knowledge(
            query,
            self.embed_client,
            depth_limit=d_lim,
            flash_limit=f_lim,
            since_hours=hrs,
        )
        depths_out = []
        for d in res["depths"]:
            hit_chunk = (d.get("matched_chunk") or "").strip()
            opening = d["content"][:350].strip()
            raw_excerpt = (
                f"【开篇原文】{opening}...\n【高相关原文段落】{hit_chunk[:850]}"
                if (hit_chunk and hit_chunk[:80] != opening[:80])
                else (hit_chunk or d["content"])[:950]
            )
            depths_out.append({
                "title": d["title"],
                "source": d["source_name"],
                "author_or_org": d["author_or_org"],
                "is_trading_desk": bool(d["is_trading_desk"]),
                "published_at": d["published_at"][:16],
                "sim_score": d.get("sim_score"),
                "url": d["url"],
                "pdf_url": d.get("pdf_url") or "",
                "raw_excerpt": raw_excerpt,
            })

        flashes_out = [
            {
                "title": f["title"],
                "source": f["source_name"],
                "published_at": f["published_at"],
                "importance": f.get("importance") or "",
                "sim_score": f.get("sim_score"),
                "url": f.get("url") or "",
                "raw_content": f["content"][:420],
            }
            for f in res["flashes"]
        ]

        return {
            "search_engine": f"BAAI/bge-m3 纯向量检索 ({res['model']})" if res["mode"] == "vector" else "SQL 原文直查",
            "matched_depth_reports_count": len(depths_out),
            "matched_flashes_count": len(flashes_out),
            "depth_reports": depths_out,
            "flashes": flashes_out,
        }

    def _tool_recent_telegraphs(self, force_refresh: bool) -> dict:
        if force_refresh:
            from agents.telegraph_monitor.agent import run as run_telegraph

            run_telegraph(settings=self.settings, dry_run=True, collect_only=False)

        scored = self.repo.get_recent_high_value_flashes(hours=24, levels=("S", "A", "B"))
        if not scored:
            raw_recent = self.repo.get_recent_news_context(limit=10)
            return {
                "count": len(raw_recent),
                "items": [
                    {
                        "time": r["published_at"],
                        "source": r["source_name"],
                        "title": r["title"],
                        "content": r["content"][:260],
                        "url": r.get("url") or "",
                    }
                    for r in raw_recent
                ],
            }

        return {
            "count": len(scored[:10]),
            "items": [
                {
                    "time": r["published_at"],
                    "level": r["importance"],
                    "source": r["source_name"],
                    "title": r["title"],
                    "content": r["content"][:260],
                    "url": r.get("url") or "",
                }
                for r in scored[:10]
            ],
        }

    def _tool_smallcap_screener(self, top_n: int) -> dict:
        from quant.strategy6_smallcap_jan_apr import query_full_market_smallcap_picks

        res = query_full_market_smallcap_picks(top_n)
        return {
            "calendar_warning": res["calendar_warning"],
            "scanned_total": res["scanned_total"],
            "pre_passed": res["pre_passed"],
            "double_profit_safe_in_top100": res["fin_safe_in_probe"],
            "picks": [
                {
                    "code": p["code"],
                    "name": p["name"],
                    "total_mv_yi": round(p["total_mv_yi"], 2),
                    "price": round(p["price"], 2),
                    "pct_change": f"{p['pct']:+.2f}%",
                    "industry": p["industry"],
                    "concepts": p["concepts"][:5],
                    "annual_report": f"{p['fin']['annual_title']} 营收{p['fin']['annual_rev_yi']:.1f}亿 / 扣非{p['fin']['annual_deduct_wan']:.0f}万",
                    "latest_quarter": f"{p['fin']['latest_q_title']} 扣非+{p['fin']['latest_q_deduct_wan']:.0f}万",
                }
                for p in res["picks"]
            ],
        }

    def _tool_mainline_screener(self, concept_keyword: str) -> dict:
        import pandas as pd
        from quant.mainline_screener import (
            fetch_pool_with_fallback,
            get_recent_trade_date_str,
            safe_fetch_ljqs_ths,
            safe_fetch_ths_industry_summary,
            screen_mainline_sectors,
            screen_sector_core_stocks,
            screen_sina_concept_stocks,
        )

        trade_dt = get_recent_trade_date_str()
        ths_ind = safe_fetch_ths_industry_summary()
        zt_df = fetch_pool_with_fallback("stock_zt_pool_em", trade_dt)
        prev_zt_df = fetch_pool_with_fallback("stock_zt_pool_previous_em", trade_dt)
        strong_df = fetch_pool_with_fallback("stock_zt_pool_strong_em", trade_dt)
        ljqs_df = safe_fetch_ljqs_ths()
        zt_codes = set(zt_df["代码"].astype(str).str.zfill(6)) if not zt_df.empty else set()

        if concept_keyword:
            matched_ths = (
                ths_ind[ths_ind["板块"].astype(str).str.contains(concept_keyword, na=False)]
                if not ths_ind.empty
                else pd.DataFrame()
            )
            ths_names = matched_ths["板块"].astype(str).tolist()[:3]
            ths_picks = screen_sector_core_stocks(ths_names, ljqs_df, strong_df, prev_zt_df, zt_codes) if ths_names else {}
            sina_picks = screen_sina_concept_stocks(keyword=concept_keyword, top_concepts=2)
            return {
                "mode": f"定向板块/概念穿透: {concept_keyword}",
                "industry_picks": ths_picks,
                "concept_picks": sina_picks,
            }

        top_sec_df = screen_mainline_sectors(ths_ind, zt_df, prev_zt_df, strong_df) if not ths_ind.empty else pd.DataFrame()
        if top_sec_df.empty:
            sina_fallback = screen_sina_concept_stocks(keyword="", top_concepts=3)
            return {
                "mode": "全市场主线扫描（新浪领涨概念兜底）",
                "top_sectors": [],
                "concept_picks": sina_fallback,
                "message": "同花顺大容量主线门槛今日暂未命中，已返回新浪实时领涨大容量概念核心股。",
            }

        top_names = top_sec_df["板块"].astype(str).tolist()
        picks_map = screen_sector_core_stocks(top_names, ljqs_df, strong_df, prev_zt_df, zt_codes)
        return {
            "mode": "全市场 Top 3 持续主线板块掘金",
            "top_sectors": top_sec_df.to_dict(orient="records"),
            "core_stock_picks_by_sector": picks_map,
        }

    def _tool_kb_status(self) -> dict:
        depth_stats = self.repo.get_depth_summary()
        flash_stats = self.repo.get_db_summary()
        vec_stats = self.repo.get_vector_summary(self.settings.embedding_model)
        return {
            "embedding_enabled": self.embed_client.is_configured(),
            "embedding_model": self.settings.embedding_model,
            "background_gatekeeper_model": self.settings.fast_llm_model,
            "assistant_brain_model": self.settings.llm_model,
            "depth_articles_total": depth_stats["total"],
            "trading_desk_vip_reports": depth_stats["trading_desk"],
            "depth_articles_vectorized": f"{vec_stats['depth_embedded']} / {vec_stats['depth_total']} ({vec_stats['depth_chunks']} 切片)",
            "telegraph_flashes_total": flash_stats["total"],
            "telegraph_pushed_alerts": flash_stats["pushed"],
            "telegraph_flashes_vectorized": f"{vec_stats['flash_embedded']} / {vec_stats['flash_eligible']}",
        }
