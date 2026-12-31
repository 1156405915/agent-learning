"""
飞书长连接（WebSocket）双向指令中心模块。
职责：
  1. 无需公网域名与内网穿透，基于飞书官方 lark-oapi 长连接实时接收私聊及群 @机器人 指令；
  2. 内置 message_id 幂等防重与后台异步工作线程池，确保 1 毫秒内向飞书返回 ACK，绝不因长耗时计算触发飞书重推；
  3. 打通本项目全部核心投研与量化工具：
     - 个股实时盘口 & 日内做 T 高抛低吸挂单卡（如发送 `301536` 或 `做T 301536 1000`）
     - 个人持仓维护与一键盈亏/做T/新闻排雷总览（如发送 `持仓 301536 1000 90.5`、`持仓`、`清仓 301536`）
     - 全 A 股 ~3,950 只无死角盈利小市值选股（如发送 `选股` 或 `选股 10`）
     - 7×24 重磅财经快讯查阅与即时刷新（如发送 `快讯` 或 `刷新快讯`）
     - 挂载本地 SQLite 实时新闻库的 AI 投研自由问答（发送任意自然语言问题）
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import re
import threading

from core.config import Settings, get_logger
from core.embedding import EmbeddingClient
from core.llm import LLMClient
from core.notify.feishu import FeishuNotifier
from core.storage.news_db import NewsRepository

logger = get_logger("core.bot.feishu_ws")

# 清理群聊中飞书自动注入的 @_user_1 等提及占位符
_AT_MENTION_RE = re.compile(r"@_user_\d+\s*|@_all\s*")
_CODE_ONLY_RE = re.compile(r"^(\d{6})$")
_T0_CMD_RE = re.compile(r"^(?:做t|做T|t|T)\s*(\d{6})(?:\s+(\d+))?$")
_HOLD_ADD_RE = re.compile(r"^(?:持仓|买|买入|加仓)\s+(\d{6})\s+(\d+)(?:\s+([\d.]+))?$")
_HOLD_DEL_RE = re.compile(r"^(?:删持仓|清仓|卖|删除)\s+(\d{6})$")
_PICK_CMD_RE = re.compile(r"^(?:选股|小市值)(?:\s+(\d+))?$")
_SEARCH_CMD_RE = re.compile(r"^(?:搜|搜索|研报)\s+(.+)$")

_QA_SYSTEM_PROMPT = """你是一位专业的 A 股私人量化与事件驱动投研助理，正在飞书上回复主人的提问。
回答要求：
1. 严格结合下方经本地 AI 语义向量检索引擎（BAAI/bge-m3）召回的【匹配的深度研报/追风交易台长文核心切片】与【匹配的7×24历史/最新快讯】作答，有硬核数字（如增速、目标价、供需测算）务必引用，不瞎编未发生的新闻；
2. 采用“交易台”干练叙事风格：先给核心结论与边际变化，再列数据论据，最后点明受益/受损的 A 股细分方向与风险点；
3. 语言紧凑清晰，控制在 450 字以内，方便手机端阅读。"""


def build_help_card_markdown() -> str:
    """生成飞书机器人快捷指令菜单卡片正文。"""
    return (
        "直接回复以下关键词或代码，随时调动你的私人量化与投研引擎：\n\n"
        "**1️⃣ 个股实时做 T 作战卡**\n"
        "• 直接发 6 位代码：`301536` 或 `510300`\n"
        "• 指定底仓股数：`做T 301536 1000`\n\n"
        "**2️⃣ 我的持仓管理 & 一键排雷体检**\n"
        "• 录入/更新持仓：`持仓 301536 1000 90.5` *(代码 股数 成本价)*\n"
        "• 查看持仓盈亏+做T+最新资讯：`持仓` 或 `排雷`\n"
        "• 移除已清仓股票：`清仓 301536`\n\n"
        "**3️⃣ 全 A 股无死角盈利小市值选股**\n"
        "• 扫全市场最小 Top 6：`选股` *(或 `选股 10`)*\n\n"
        "**4️⃣ AI 语义向量双库秒搜（深度研报 + 历史电报）**\n"
        "• 按语义或代码直搜：`搜 消费复苏` 或 `研报 大家不敢花钱利好谁` 或 `搜 追风交易台`\n"
        "• 查看本地知识库与向量索引进度：`知识库`\n\n"
        "**5️⃣ 7×24 快讯查阅 & AI 投研自由问答**\n"
        "• 查近期电报：`快讯` 或 `刷新快讯`\n"
        "• 直接提问（自动 `bge-m3` 语义向量召回研报切片+电报）：`版块 消费呢` / `小金属和创新药明年怎么看？`"
    )


def _handle_t0_query(code: str, explicit_shares: int | None, repo: NewsRepository) -> tuple[str, str, str]:
    """测算单只股票或 ETF 的 v2.0 自适应近端分位重锚网格、新闻催化联动与分时黄线乖离，返回飞书交互卡片三元组。"""
    from quant.intraday_t0_helper import (
        calc_a_share_t0_fee,
        calc_cdp_atr_grid,
        fmt_px,
        to_full_symbol,
    )

    shares = explicit_shares
    saved_cost = 0.0
    if shares is None:
        for h in repo.list_holdings():
            if h["code"] == code:
                shares = int(h["shares"])
                saved_cost = float(h["cost_price"] or 0.0)
                break

    full_sym = to_full_symbol(code)
    grid = calc_cdp_atr_grid(full_sym)
    q = grid["quote"]
    dec = grid["decimals"]
    anc = grid["anchor_px"]
    bc = grid["base_close"]

    default_shares = 10000 if grid["is_etf_bond"] and q["price"] < 2.0 else 1000
    total_shares = shares if (shares and shares > 0) else default_shares
    t_shares = max(100, (int(total_shares * 0.35) // 100) * 100) if total_shares >= 200 else 100

    vwap_bias = (q["price"] - q["vwap"]) / q["vwap"] * 100.0 if q["vwap"] > 0 else 0.0
    if grid["is_bull_trend"]:
        trend_tip = "🟢 多头占优（网格已上倾：宜回踩低吸做 **正T** 为主，防过早卖飞）"
    elif grid["is_bear_trend"]:
        trend_tip = "🟡 均线下弱势（网格已下倾：宜反抽优先 **倒T先卖** 降成本，低吸严等拐头）"
    else:
        trend_tip = "🔵 震荡箱体（脉冲偏离黄线滞涨高抛、急杀止跌拐头低吸）"

    pnl_line = ""
    if saved_cost > 0:
        pnl_yuan = (q["price"] - saved_cost) * total_shares
        pnl_pct = (q["price"] / saved_cost - 1.0) * 100.0
        pnl_line = f"**💰 持仓盈亏**：成本 `{fmt_px(saved_cost, dec)}` ➔ 浮盈亏 **`{pnl_yuan:+.0f} 元 ({pnl_pct:+.2f}%)`**\n"

    fee_est = calc_a_share_t0_fee(grid["sell_1"], anc, t_shares, grid["is_etf_bond"])
    expected_net = (grid["sell_1"] - anc) * t_shares - fee_est
    news_summary = grid["news_catalyst"]["summary"]

    body = (
        f"**📌 实时盘口**：现价 **`{fmt_px(q['price'], dec)}`** (`{q['pct']:+.2f}%`) ｜ "
        f"分时黄线 `{fmt_px(q['vwap'], dec)}` (偏离 `{vwap_bias:+.2f}%`，阈值 `±{grid['vwap_trigger_pct']:.2f}%`)\n"
        f"{pnl_line}"
        f"**📏 真实股性**：近端日内中位全振幅 `{grid['recent_amp_pct']:.2f}%` *(14日ATR `{grid['atr_pct']:.1f}%`)* ｜ MA20 `{fmt_px(grid['ma20'], dec)}`\n"
        f"**🧭 趋势定调**：{trend_tip}\n"
        f"**📰 新闻联动**：{news_summary}\n"
        f"**📦 机动仓位**：底仓 `{total_shares}` ➔ 单笔做 T **`{t_shares}`**（预估单趟净利 `~{expected_net:.1f} 元`）\n"
        "---\n"
        f"🎯 **v2.0 自适应做 T 区间** *[{grid['anchor_mode']}]*\n"
        f"• 🔴 第二强压高抛：**`{fmt_px(grid['sell_2'], dec)}`** *(较中轴 `{(grid['sell_2']/anc-1)*100:+.2f}%` / 较昨收 `{(grid['sell_2']/bc-1)*100:+.2f}%`)*\n"
        f"• 🟠 **第一常规高抛：`{fmt_px(grid['sell_1'], dec)}`** *(较中轴 `{(grid['sell_1']/anc-1)*100:+.2f}%`)* ➔ 脉冲触带拐头卖\n"
        f"• ⚪ **动态平 T 中轴：`{fmt_px(grid['cdp'], dec)}`** *(回踩分时黄线或中轴落袋)*\n"
        f"• 🟢 **第一常规低吸：`{fmt_px(grid['buy_1'], dec)}`** *(较中轴 `{(grid['buy_1']/anc-1)*100:+.2f}%`)* ➔ 急杀止跌拐头买\n"
        f"• 🔵 第二深水低吸：**`{fmt_px(grid['buy_2'], dec)}`** *(较中轴 `{(grid['buy_2']/anc-1)*100:+.2f}%` / 较昨收 `{(grid['buy_2']/bc-1)*100:+.2f}%`)*"
    )
    tpl = "red" if q["pct"] > 0 else ("green" if q["pct"] < 0 else "blue")
    return f"⚡ v2.0 日内做 T 作战卡：{q['name']} ({q['code']})", tpl, body


def _fetch_latest_stock_headline(code: str) -> str:
    """拉取单只持仓股最新一条专属新闻标题，用于持仓体检排雷提醒。"""
    import akshare as ak

    try:
        df = ak.stock_news_em(symbol=code)
        if df is not None and not df.empty:
            row = df.iloc[0]
            title = str(row.get("新闻标题") or "").strip()
            pub = str(row.get("发布时间") or "").strip()[:16]
            if title:
                return f"`{pub}` {title}"
    except Exception:
        pass
    return "暂无最新异常资讯"


def _handle_portfolio_overview(repo: NewsRepository) -> tuple[str, str, str]:
    """汇总用户全部持仓股/ETF 的实时涨跌、账面盈亏、v2.0 自适应做 T 高低位及最新资讯催化。"""
    from quant.intraday_t0_helper import calc_cdp_atr_grid, fmt_px, to_full_symbol

    holdings = repo.list_holdings()
    if not holdings:
        return (
            "💼 我的持仓总览（当前为空）",
            "blue",
            "你还没有录入任何持仓股票或 ETF。\n\n👉 直接回复格式：**`持仓 301536 1000 78.5`** 或 **`持仓 515880 10000 0.368`** 即可秒级添加！",
        )

    blocks: list[str] = []
    total_mkt_val = 0.0
    total_pnl = 0.0
    has_cost_count = 0

    for idx, h in enumerate(holdings, 1):
        code = h["code"]
        shares = int(h["shares"])
        cost = float(h["cost_price"] or 0.0)
        try:
            grid = calc_cdp_atr_grid(to_full_symbol(code))
            q = grid["quote"]
            dec = grid["decimals"]
            mkt_val = q["price"] * shares
            total_mkt_val += mkt_val
            headline = _fetch_latest_stock_headline(code)
            news_cat = grid["news_catalyst"]

            cost_str = "未设成本"
            if cost > 0:
                has_cost_count += 1
                pnl = (q["price"] - cost) * shares
                total_pnl += pnl
                pnl_pct = (q["price"] / cost - 1.0) * 100.0
                cost_str = f"成本 `{fmt_px(cost, dec)}` ➔ **`{pnl:+.0f}元 ({pnl_pct:+.2f}%)`**"

            cat_line = f" ｜ {news_cat['summary']}" if news_cat["hits"] else ""
            blocks.append(
                f"**{idx}. {q['name']} (`{code}`)** ｜ `{shares}`\n"
                f"• 现价：**`{fmt_px(q['price'], dec)}`** (`{q['pct']:+.2f}%`) ｜ 分时黄线 `{fmt_px(q['vwap'], dec)}` ｜ {cost_str}\n"
                f"• v2.0做T：高抛 **`{fmt_px(grid['sell_1'], dec)}`** / 中轴 `{fmt_px(grid['cdp'], dec)}` / 低吸 **`{fmt_px(grid['buy_1'], dec)}`**\n"
                f"• 最新资讯：{headline}{cat_line}"
            )
        except Exception as exc:
            blocks.append(f"**{idx}. {h['name'] or code} (`{code}`)**：行情拉取异常 ({exc})")

    header_summary = f"共持有 **{len(holdings)}** 只标的 ｜ 持仓总市值 **`{total_mkt_val:,.0f} 元`**"
    if has_cost_count > 0:
        header_summary += f" ｜ 累计浮盈亏 **`{total_pnl:+,.0f} 元`**"

    body = header_summary + "\n---\n" + "\n\n".join(blocks)
    tpl = "red" if total_pnl > 0 else ("green" if total_pnl < 0 else "indigo")
    return "💼 个人持仓实时体检 & 做T排雷卡", tpl, body


def _handle_smallcap_picks(top_n: int) -> tuple[str, str, str]:
    """执行全 A 股 ~3,950 只无死角盈利小市值双重排雷选股并格式化为飞书卡片。"""
    from quant.strategy6_smallcap_jan_apr import query_full_market_smallcap_picks

    capped_n = max(1, min(15, top_n))
    res = query_full_market_smallcap_picks(capped_n)

    lines: list[str] = []
    if res["calendar_warning"]:
        lines.append(f"**{res['calendar_warning']}**\n---")

    lines.append(
        f"全市场扫描 `{res['scanned_total']}` 只非ST股 ➔ 盘口盈利初筛 `{res['pre_passed']}` 只 ➔ "
        f"最小前100只双重财报排雷通过 `{res['fin_safe_in_probe']}` 只："
    )

    for idx, p in enumerate(res["picks"], 1):
        fin = p["fin"]
        c_str = "、".join(p["concepts"][:5]) if p["concepts"] else "常规主业"
        lines.append(
            f"**{idx}. {p['name']} (`{p['code']}`)** ｜ 总市值 **`{p['total_mv_yi']:.2f}亿`** ｜ 现价 `{p['price']:.2f}` (`{p['pct']:+.2f}%`)\n"
            f"• 排雷：`{fin['annual_title']}`营收 `{fin['annual_rev_yi']:.1f}亿`/扣非 `{fin['annual_deduct_wan']:.0f}万` ｜ "
            f"`{fin['latest_q_title']}`扣非 **`+{fin['latest_q_deduct_wan']:.0f}万`**\n"
            f"• 题材：【{p['industry']}】{c_str}"
        )

    return f"🌍 全 A 股最小市值双重排雷 Top {len(res['picks'])}", "purple", "\n\n".join(lines)


def _handle_flash_digest(cfg: Settings, repo: NewsRepository, force_refresh: bool) -> tuple[str, str, str]:
    """查询或立即刷新 7×24 财经快讯库，返回近期高优电报摘要卡片。"""
    from agents.telegraph_monitor.agent import run as run_telegraph

    scored = repo.get_recent_high_value_flashes(hours=24, levels=("S", "A", "B"))
    if force_refresh or not scored:
        # 调用 dry_run=True 完成三源抓取与 LLM 定级落库，由当前指令统一汇总卡片回复，避免在群内连发多张零散卡
        try:
            run_telegraph(settings=cfg, dry_run=True, collect_only=False)
            scored = repo.get_recent_high_value_flashes(hours=24, levels=("S", "A", "B"))
        except Exception as exc:
            logger.warning("即时刷新快讯定级异常，降级展示最新入库原始电报: %s", exc)

    if scored:
        lines: list[str] = []
        for item in scored[:8]:
            lvl = item["importance"]
            badge = "🔴[S级]" if lvl == "S" else ("🟠[A级]" if lvl == "A" else "🔵[B级]")
            secs = "·".join(item.get("sectors") or [])
            sec_part = f" ｜ 🎯 `{secs}`" if secs else ""
            reason_part = f"\n  💡 *{item['impact_reason']}*" if item.get("impact_reason") else ""
            lines.append(
                f"{badge} **{item['title']}** (`{item['published_at'][11:16]}` {item['source_name']}){sec_part}{reason_part}"
            )
        return "⚡ 近期 7×24 核心财经电报精选", "orange", "\n\n".join(lines)

    # 若尚未配置 LLM_API_KEY，直接展示库内最新采集到的原始快讯
    raw_recent = repo.get_recent_news_context(limit=8)
    if not raw_recent:
        run_telegraph(settings=cfg, dry_run=True, collect_only=True)
        raw_recent = repo.get_recent_news_context(limit=8)

    fallback_lines = [
        f"• **{r['title']}** (`{r['published_at'][11:16]}` {r['source_name']})"
        for r in raw_recent[:8]
    ]
    return (
        "📰 最新入库实时快讯（配置 LLM_API_KEY 后可自动定级推演板块）",
        "blue",
        "\n".join(fallback_lines) if fallback_lines else "当前暂无新快讯。",
    )


def _handle_knowledge_status(cfg: Settings, repo: NewsRepository) -> tuple[str, str, str]:
    """查看本地 SQLite 深度长文库、快讯库及 AI 语义向量索引的实时统计状态。"""
    depth_stats = repo.get_depth_summary()
    flash_stats = repo.get_db_summary()
    vec_stats = repo.get_vector_summary(cfg.embedding_model)
    emb_ready = EmbeddingClient(cfg).is_configured()

    status_badge = f"🟢 已启用 (`{cfg.embedding_model}`)" if emb_ready else "🟡 未配置 `EMBEDDING_API_KEY`（当前降级使用 FTS5）"
    lines = [
        f"• **AI 语义向量引擎**：{status_badge}",
        f"• **深度研报 / 长文库**：累计 **`{depth_stats['total']} 篇`**（含 👑追风交易台/外资研报 `{depth_stats['trading_desk']} 篇`）",
        f"• **长文向量覆盖度**：已向量化 **`{vec_stats['depth_embedded']} / {vec_stats['depth_total']} 篇`**（共 `{vec_stats['depth_chunks']}` 条语义段落切片）",
        f"• **7×24 财经电报库**：累计 **`{flash_stats['total']} 条`**（已推送重磅 `{flash_stats['pushed']} 条`）",
        f"• **高优电报向量覆盖**：已向量化 **`{vec_stats['flash_embedded']} / {vec_stats['flash_eligible']} 条`**",
    ]
    if emb_ready and (
        vec_stats["depth_embedded"] < vec_stats["depth_total"]
        or vec_stats["flash_embedded"] < vec_stats["flash_eligible"]
    ):
        lines.append(
            "\n💡 *提示：尚有历史存量文章待生成向量，可在服务器执行 `docker exec -d agents-runner python scripts/backfill_embeddings.py` 一键补齐。*"
        )
    return "🧬 本地投研知识库 & AI 向量索引状态", "indigo", "\n".join(lines)


def _handle_fts_search(keyword: str, cfg: Settings, repo: NewsRepository) -> tuple[str, str, str]:
    """
    调用 AI 语义向量（BAAI/bge-m3）+ FTS5 代码精确混合检索（Hybrid RRF），秒搜最契合语义的深度长文切片与历史电报。
    """
    embed_client = EmbeddingClient(cfg)
    try:
        hybrid = repo.search_knowledge_hybrid(
            keyword,
            embed_client,
            depth_limit=5,
            flash_limit=6,
        )
    except Exception as exc:
        logger.warning("语义向量检索异常，自动降级至本地 FTS5 检索: %s", exc)
        hybrid = {
            "mode": "fts5_fallback",
            "model": "",
            "depths": repo.search_depth_articles_fts(keyword, limit=5),
            "flashes": repo.search_flashes_fts(keyword, limit=6),
        }

    depth_hits = hybrid["depths"]
    flash_hits = hybrid["flashes"]
    engine_label = f"AI 向量混合检索 ({hybrid['model']})" if hybrid["mode"] == "vector_hybrid" else "FTS5 字面检索"

    if not depth_hits and not flash_hits:
        return (
            f"🔍 知识库检索：{keyword}（暂无高相关命中）",
            "blue",
            f"本地知识库（`{engine_label}`）中暂未找到与 **`{keyword}`** 高度相关的深度研报或电报快讯。",
        )

    sections: list[str] = []
    if depth_hits:
        d_lines = [f"📚 **命中深度研报 / 长文（Top {len(depth_hits)} ｜ {engine_label}）**："]
        for i, d in enumerate(depth_hits, 1):
            desk_tag = "👑`追风/外资` " if d["is_trading_desk"] else ""
            sim_tag = f" ｜ 相似度 `{d['sim_score']:.2f}`" if "sim_score" in d else ""
            links = f"[网页原文]({d['url']})"
            if d.get("pdf_url"):
                links += f" · [📄PDF研报]({d['pdf_url']})"
            raw_snippet = d.get("matched_chunk") or d["content"]
            excerpt = raw_snippet.replace("\n", " ")[:125] + "..."
            d_lines.append(
                f"**{i}. {desk_tag}{d['title']}**\n"
                f"• `{d['published_at'][:16]}` ｜ {d['source_name']}（{d['author_or_org']}，{d['char_count']}字）{sim_tag} ｜ {links}\n"
                f"• *命中片段：{excerpt}*"
            )
        sections.append("\n".join(d_lines))

    if flash_hits:
        f_lines = [f"⚡ **命中 7×24 历史电报（Top {len(flash_hits)}）**："]
        for f in flash_hits:
            lvl = f" `[{f['importance']}级]`" if f.get("importance") in ("S", "A", "B") else ""
            sim_tag = f" `(sim={f['sim_score']:.2f})`" if "sim_score" in f else ""
            url_part = f" [原文]({f['url']})" if f.get("url") else ""
            f_lines.append(
                f"• `{f['published_at'][5:16]}`{lvl} **{f['title']}** ({f['source_name']}){sim_tag}{url_part}"
            )
        sections.append("\n".join(f_lines))

    return f"🧬 智能语义检索：{keyword}", "indigo", "\n\n---\n\n".join(sections)


def _handle_free_qa(question: str, cfg: Settings, repo: NewsRepository) -> tuple[str, str, str]:
    """
    通过 AI 语义向量模型（BAAI/bge-m3）+ FTS5 混合检索（Hybrid RAG）从本地深度研报库与 7×24 电报库精准召回核心证据切片，
    交由 DeepSeek 回答用户的任意口语化或专业投研提问。
    """
    if not cfg.llm_api_key or cfg.llm_api_key.startswith("sk-在这里"):
        return (
            "💡 尚未配置大模型密钥",
            "blue",
            "自由问答需要在 `.env` 中配置有效的 `LLM_API_KEY`（如 DeepSeek 密钥）。\n\n"
            "不过**无需生成大模型密钥**的量化与检索指令现在已可直接使用：\n"
            "• 发 **`搜 消费复苏`** 秒搜本地深度研报与历史电报\n"
            "• 发 **`301536`** 查实时做 T 高低点\n"
            "• 发 **`持仓 301536 1000 90.5`** 管理持仓\n"
            "• 发 **`选股`** 跑全 A 股 3,950 只盈利小市值选股",
        )

    embed_client = EmbeddingClient(cfg)
    try:
        hybrid = repo.search_knowledge_hybrid(
            question,
            embed_client,
            depth_limit=3,
            flash_limit=10,
        )
    except Exception as exc:
        logger.warning("自由问答向量检索异常，平滑降级至 FTS5 召回: %s", exc)
        hybrid = {
            "mode": "fts5_fallback",
            "model": "",
            "depths": repo.search_depth_articles_fts(question, limit=3),
            "flashes": repo.search_flashes_fts(question, limit=10),
        }

    matched_depths = hybrid["depths"]
    matched_flashes = hybrid["flashes"]
    # 补充最新 6 条全局快讯兜底（应对“今天市场整体怎么了”这类无特定方向提问）
    recent_global = repo.get_recent_news_context(limit=6)

    depth_ctx_lines: list[str] = []
    for idx, d in enumerate(matched_depths, 1):
        # 优先注入向量检索精确定位到的高相似正文切片（matched_chunk），避免长研报中后段核心数据被截断丢失
        hit_chunk = (d.get("matched_chunk") or "").strip()
        opening = d["content"][:380].strip()
        if hit_chunk and hit_chunk[:80] != opening[:80]:
            evidence_text = f"【开篇导读】{opening}...\n【高相似命中段落】{hit_chunk[:850]}"
        else:
            evidence_text = (hit_chunk or d["content"])[:950]
        sim_note = f", 语义相似度={d['sim_score']:.2f}" if "sim_score" in d else ""
        depth_ctx_lines.append(
            f"【深度资料 {idx}】《{d['title']}》({d['source_name']}/{d['author_or_org']}, {d['published_at'][:16]}{sim_note})\n"
            f"{evidence_text}"
        )

    seen_flash_titles: set[str] = set()
    flash_ctx_lines: list[str] = []
    for r in matched_flashes + recent_global:
        t = r["title"]
        if t in seen_flash_titles:
            continue
        seen_flash_titles.add(t)
        flash_ctx_lines.append(f"- [{r['published_at']}] ({r['source_name']}) {t}：{r['content'][:180]}")
        if len(flash_ctx_lines) >= 14:
            break

    depth_block = "\n\n".join(depth_ctx_lines) if depth_ctx_lines else "（未检索到高相似度的深度长文/研报）"
    news_block = "\n".join(flash_ctx_lines) if flash_ctx_lines else "（本地快讯库暂无相关记录）"
    user_prompt = (
        f"=== 一、本地知识库召回的深度研报与长文（共 {len(matched_depths)} 篇） ===\n{depth_block}\n\n"
        f"=== 二、本地知识库召回与最新实时财经电报（共 {len(flash_ctx_lines)} 条） ===\n{news_block}\n\n"
        f"=== 三、用户提问 ===\n{question}"
    )

    llm = LLMClient(cfg)
    answer = llm.chat(
        system_prompt=_QA_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.35,
    )
    if hybrid["mode"] == "vector_hybrid":
        footer = (
            f"\n\n---\n*🧬 本次回答已由 AI 语义向量引擎 (`{hybrid['model']}`) 混合检索关联 "
            f"`{len(matched_depths)}` 篇深度研报/长文 + `{len(matched_flashes)}` 条相关电报*"
        )
    else:
        footer = (
            f"\n\n---\n*🔎 当前未启用向量密钥（已降级本地 FTS5 检索）关联 "
            f"`{len(matched_depths)}` 篇深度研报/长文 + `{len(matched_flashes)}` 条相关电报*"
        )
    return "🧠 AI 投研助理回复", "wathet", answer + footer


def process_feishu_command(raw_text: str, chat_id: str, cfg: Settings) -> None:
    """
    解析单条用户飞书文本指令，路由至对应量化/投研处理器并将交互卡片原路推回当前会话。
    """
    notifier = FeishuNotifier(cfg)
    repo = NewsRepository(cfg.news_db_path)
    text = _AT_MENTION_RE.sub("", raw_text or "").strip()

    if not text or text.lower() in ("帮助", "菜单", "help", "?", "？", "你好", "hi", "hello"):
        notifier.send_card(
            "🤖 私人量化 & 7×24 投研指令中心",
            build_help_card_markdown(),
            header_template="blue",
            receive_id=chat_id,
            receive_id_type="chat_id",
        )
        return

    # 1. 录入或更新持仓：持仓 301536 1000 90.5
    m_add = _HOLD_ADD_RE.match(text)
    if m_add:
        code, shares_s, cost_s = m_add.group(1), m_add.group(2), m_add.group(3)
        from quant.intraday_t0_helper import (
            fetch_realtime_quote_and_vwap,
            fmt_px,
            get_price_decimals,
            to_full_symbol,
        )

        full_sym = to_full_symbol(code)
        dec = get_price_decimals(full_sym)
        q = fetch_realtime_quote_and_vwap(full_sym)
        shares = int(shares_s)
        cost = float(cost_s) if cost_s else 0.0
        repo.upsert_holding(code, q["name"], shares, cost)
        cost_desc = f"`{fmt_px(cost, dec)} 元`" if cost > 0 else "`未填`"
        notifier.send_card(
            f"✅ 已更新持仓：{q['name']} ({code})",
            f"• **持仓数量**：`{shares}`\n• **持仓成本**：{cost_desc}\n• **当前现价**：`{fmt_px(q['price'], dec)} 元 ({q['pct']:+.2f}%)`\n\n"
            f"👉 直接回复 **`持仓`** 可一键查看所有持仓盈亏、v2.0做T区间与排雷资讯；回复 **`{code}`** 查看详细做T卡。",
            header_template="green",
            receive_id=chat_id,
            receive_id_type="chat_id",
        )
        return

    # 2. 删除/清仓持仓：清仓 301536
    m_del = _HOLD_DEL_RE.match(text)
    if m_del:
        code = m_del.group(1)
        removed = repo.remove_holding(code)
        msg = f"已将 `{code}` 从持仓列表中移除。" if removed else f"持仓列表中未找到 `{code}`。"
        notifier.send_text(f"🗑️ {msg}", receive_id=chat_id, receive_id_type="chat_id")
        return

    # 3. 查看全部持仓体检与排雷：持仓 / 我的持仓 / 排雷
    if text in ("持仓", "我的持仓", "排雷", "体检"):
        title, tpl, body = _handle_portfolio_overview(repo)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 4. 单股实时做 T 作战卡：301536 或 做T 301536 1000
    m_code = _CODE_ONLY_RE.match(text)
    m_t0 = _T0_CMD_RE.match(text)
    if m_code or m_t0:
        code = m_code.group(1) if m_code else m_t0.group(1)  # type: ignore[union-attr]
        exp_shares = int(m_t0.group(2)) if (m_t0 and m_t0.group(2)) else None
        title, tpl, body = _handle_t0_query(code, exp_shares, repo)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 5. 全 A 股无死角盈利小市值选股：选股 / 选股 10
    m_pick = _PICK_CMD_RE.match(text)
    if m_pick:
        top_n = int(m_pick.group(1)) if m_pick.group(1) else 6
        notifier.send_text(
            f"⏳ 正在为您扫描全 A 股 ~3,950 只股票并核验年报+最新季报双重排雷（Top {top_n}），约需 15~30 秒...",
            receive_id=chat_id,
            receive_id_type="chat_id",
        )
        title, tpl, body = _handle_smallcap_picks(top_n)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 5.2 查看知识库与向量索引进度：知识库 / 向量 / 向量状态
    if text in ("知识库", "向量", "向量状态", "索引状态"):
        title, tpl, body = _handle_knowledge_status(cfg, repo)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 5.5 AI 语义向量 + FTS5 双库混合秒搜：搜 消费复苏 / 研报 AI制药
    m_search = _SEARCH_CMD_RE.match(text)
    if m_search:
        kw = m_search.group(1).strip()
        title, tpl, body = _handle_fts_search(kw, cfg, repo)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 6. 快讯查阅与刷新：快讯 / 刷新快讯
    if text in ("快讯", "新闻", "电报", "刷新快讯", "抓快讯"):
        force_ref = text in ("刷新快讯", "抓快讯")
        if force_ref:
            notifier.send_text(
                "⏳ 正在并发拉取财联社/同花顺/富途最新电报并执行投研定级，请稍候...",
                receive_id=chat_id,
                receive_id_type="chat_id",
            )
        title, tpl, body = _handle_flash_digest(cfg, repo, force_refresh=force_ref)
        notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")
        return

    # 7. 默认走自然语言 AI 投研问答
    title, tpl, body = _handle_free_qa(text, cfg, repo)
    notifier.send_card(title, body, header_template=tpl, receive_id=chat_id, receive_id_type="chat_id")


class FeishuBotServer:
    """
    飞书长连接双向指令监听器。
    支持作为独立前台服务启动（`python main.py bot`），也支持在 `python main.py serve` 中作为后台守护线程与定时任务同进程共存。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._seen_ids: deque[str] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._worker_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="feishu-cmd")

    def is_configured(self) -> bool:
        """检查是否已配置真实可用的飞书自建应用凭证。"""
        app_id = self.settings.feishu_app_id
        app_secret = self.settings.feishu_app_secret
        return bool(app_id and app_secret and not app_id.startswith("cli_在这里"))

    def _safe_dispatch(self, user_text: str, chat_id: str) -> None:
        """后台工作线程安全执行包装器：捕获业务异常并向飞书用户反馈可读错误提示。"""
        try:
            process_feishu_command(user_text, chat_id, self.settings)
        except Exception as exc:
            logger.exception("处理飞书指令异常 | chat_id=%s | text=%s", chat_id, user_text)
            try:
                FeishuNotifier(self.settings).send_text(
                    f"⚠️ 指令执行遇到异常：{exc}",
                    receive_id=chat_id,
                    receive_id_type="chat_id",
                )
            except Exception:
                pass

    def start_blocking(self) -> None:
        """在当前线程阻塞启动飞书 WebSocket 长连接客户端（自动为子线程绑定独立 asyncio 事件循环）。"""
        import lark_oapi as lark
        from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
        import lark_oapi.ws.client as lark_ws_client

        if not self.is_configured():
            raise ValueError("未配置有效的 FEISHU_APP_ID / FEISHU_APP_SECRET，无法启动飞书长连接机器人。")

        # 为当前线程绑定全新 asyncio 事件循环并同步赋给 lark_ws_client.loop，保证在守护子线程中也能稳定运行
        thread_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(thread_loop)
        lark_ws_client.loop = thread_loop

        def _on_message(data: P2ImMessageReceiveV1) -> None:
            if not data or not data.event or not data.event.message:
                return
            sender = data.event.sender
            if sender and sender.sender_type and sender.sender_type != "user":
                return

            msg = data.event.message
            msg_id = str(msg.message_id or "")
            if msg_id:
                with self._lock:
                    if msg_id in self._seen_ids:
                        return
                    self._seen_ids.append(msg_id)

            chat_id = str(msg.chat_id or "")
            if not chat_id:
                return

            msg_type = str(msg.message_type or "text")
            if msg_type != "text":
                self._worker_pool.submit(
                    FeishuNotifier(self.settings).send_text,
                    "🤖 目前支持文本指令（如发 `帮助`、`301536`、`持仓`、`选股`、`快讯` 或直接提问）。",
                    receive_id=chat_id,
                    receive_id_type="chat_id",
                )
                return

            try:
                content_obj = json.loads(msg.content or "{}")
            except json.JSONDecodeError:
                content_obj = {}
            user_text = str(content_obj.get("text") or "").strip()

            logger.info("收到飞书消息 | chat_id=%s | msg_id=%s | text=%s", chat_id, msg_id, user_text)
            # 1 毫秒内将业务执行卸载到线程池并立即返回 ACK，防止飞书判定超时重推
            self._worker_pool.submit(self._safe_dispatch, user_text, chat_id)

        handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(_on_message)
            .build()
        )
        ws_client = lark.ws.Client(
            self.settings.feishu_app_id,
            self.settings.feishu_app_secret,
            event_handler=handler,
            log_level=lark.LogLevel.INFO,
        )
        logger.info("🚀 飞书长连接双向指令中心已启动（在飞书发送 '帮助' 可查看全部指令）...")
        ws_client.start()

    def start_in_daemon_thread(self) -> threading.Thread | None:
        """
        以守护子线程方式后台启动飞书双向监听，供 `python main.py serve` 与 APScheduler 定时调度同进程共生。
        若未启用或未配置飞书自建应用凭证，则优雅跳过并记录提示。
        """
        if not self.settings.enable_feishu_bot:
            logger.info("ENABLE_FEISHU_BOT=false，已跳过启动飞书双向指令监听。")
            return None
        if not self.is_configured():
            logger.info("未检测到 FEISHU_APP_ID / FEISHU_APP_SECRET，仅运行定时任务，不启动飞书双向监听。")
            return None

        t = threading.Thread(target=self.start_blocking, name="feishu-ws-daemon", daemon=True)
        t.start()
        return t
