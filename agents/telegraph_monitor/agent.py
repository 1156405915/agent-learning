"""
7×24 新闻采集入库 + 向量前置语义去重 + 大小模型分层过筛推送 Agent 主流程模块。

v2.1 极简原始事实与向量前置流水线：
  1. 四源原生直连并发采集 -> 100% 原始标题/正文/链接纯净落盘 SQLite；
  2. 极简盘口价格流水账秒筛 -> `BAAI/bge-m3` 前置批量向量化 + 跨源/跨语言同事件余弦语义去重（带公司主体防误杀）；
  3. 第一棒【免费门卫初筛】（硅基流动免费 `Qwen/Qwen3.5-4B`，8条小批次、关闭思考模式）：将 90%+ 的 B/NOISE 零成本过滤归档；
  4. 第二棒【总监重磅终审】（旗舰 `DeepSeek`）：仅当免费门卫发现疑似 `S / A` 级重磅（每天寥寥数条）时才唤醒终审把关，
     既实现日常近乎 0 成本运行，又保证推到飞书手机端的红/橙色卡片零误报且具备高水准产业链传导逻辑。
"""

from __future__ import annotations

from datetime import datetime
import json

from agents.telegraph_monitor.collector import collect_all_telegraphs
from agents.telegraph_monitor.filter import prepare_and_dedup_candidates
from agents.telegraph_monitor.prompts import (
    TELEGRAPH_TRIAGE_SYSTEM_PROMPT,
    build_triage_user_prompt,
    parse_llm_triage_json,
)
from core.config import Settings, get_logger
from core.embedding import EmbeddingClient
from core.llm import LLMClient
from core.notify.feishu import FeishuNotifier
from core.storage.news_db import NewsRepository

logger = get_logger("agents.telegraph_monitor")

_SENTIMENT_LABELS = {
    "BULL": "📈 明确利好",
    "BEAR": "📉 突发利空",
    "NEUTRAL": "⚖️ 中性 / 多空博弈",
}

MAX_CARD_CONTENT_CHARS = 1200
# 免费 4B 小模型单次批处理条数上限（控制单批 <=8 条以保证 100% 稳定的 JSON 数组闭合）
FAST_GATEKEEPER_CHUNK_SIZE = 8


def is_in_quiet_window(now_dt: datetime, quiet_start: str, quiet_end: str) -> bool:
    """判断当前时间是否处于夜间完全静默免打扰时段（如 '23:30' ~ '07:30' 跨零点区间）。"""
    if not quiet_start or not quiet_end or quiet_start == quiet_end:
        return False
    cur_hm = now_dt.strftime("%H:%M")
    if quiet_start > quiet_end:
        return cur_hm >= quiet_start or cur_hm < quiet_end
    return quiet_start <= cur_hm < quiet_end


def build_feishu_card_content(
    row: dict,
    eval_info: dict,
    matched_holdings: list[dict] | None = None,
) -> tuple[str, str, str]:
    """
    构建 S/A 级重磅电报的飞书彩色卡片。
    若该条电报原文或受影响方向直接命中用户的个人持仓，自动在卡片顶部置顶高亮预警。
    """
    level = eval_info["importance"]
    if level == "S":
        header_template = "red"
        prefix = "🔴 【S级突发重磅】"
    else:
        header_template = "orange"
        prefix = "🟠 【A级行业催化】"

    card_title = f"{prefix}{row['title']}"
    sent_label = _SENTIMENT_LABELS.get(eval_info["sentiment"], "⚖️ 中性观察")
    sectors = eval_info.get("sectors") or []
    sector_tags = " 、 ".join(f"**`{s}`**" for s in sectors) if sectors else "全市场宏观 / 综合"
    reason = eval_info.get("impact_reason") or "请关注事件后续政策与盘面资金反馈。"

    full_text = row["content"].strip()
    is_truncated = len(full_text) > MAX_CARD_CONTENT_CHARS
    snippet = (
        full_text[:MAX_CARD_CONTENT_CHARS] + "…（长文已节选，请点下方链接读全文）"
        if is_truncated
        else full_text
    )

    lines: list[str] = []
    if matched_holdings:
        hold_str = "、".join(f"**`{h['name']}({h['code']})`**" for h in matched_holdings)
        lines.append(f"🚨 **持仓关联提醒**：本条快讯可能关联你的持仓 {hold_str}！\n---")

    lines.extend([
        f"**📡 信息来源**：{row['source_name']} ｜ `{row['published_at']}`",
        f"**🧭 多空定调**：{sent_label}",
        f"**🎯 参考方向**：{sector_tags}",
        f"**💡 核心逻辑**：{reason}",
        "---",
        f"**📰 原始电报全文**：\n{snippet}",
    ])
    if row.get("url"):
        lines.append(f"\n[🔗 点击打开 {row['source_name']} 官方原文]({row['url']})")

    return card_title, header_template, "\n".join(lines)


def _match_holdings_in_alert(row: dict, eval_info: dict, holdings: list[dict]) -> list[dict]:
    """轻量检测即将推送的 S/A 级电报是否点名或关联用户的持仓标的。"""
    if not holdings:
        return []
    blob = f"{row['title']} {row['content']} {' '.join(eval_info.get('sectors') or [])}"
    hits: list[dict] = []
    for h in holdings:
        clean_name = (
            (h.get("name") or "")
            .replace("ETF", "")
            .replace("国泰", "")
            .replace("华夏", "")
            .replace("易方达", "")
            .strip()
        )
        if h["code"] in blob or (len(clean_name) >= 2 and clean_name in blob):
            hits.append(h)
    return hits


def _evaluate_with_tiered_models(candidates: list[dict], cfg: Settings) -> dict[int, dict]:
    """
    执行【Qwen/Qwen3.5-4B 免费门卫小批量初筛 ➔ DeepSeek 重磅候选二次终审】双层路由。
    """
    fast_llm = LLMClient(cfg, use_fast=True)
    deep_llm = LLMClient(cfg, use_fast=False)

    if not fast_llm.is_configured() and not deep_llm.is_configured():
        raise ValueError("未配置可用的 FAST_LLM_API_KEY / EMBEDDING_API_KEY 或 LLM_API_KEY。")

    gatekeeper = fast_llm if fast_llm.is_configured() else deep_llm
    eval_map: dict[int, dict] = {}

    logger.info(
        "[3/4] 启动第一棒门卫初筛 | model=%s | 待筛唯一快讯=%s 条",
        gatekeeper.default_model,
        len(candidates),
    )

    for start in range(0, len(candidates), FAST_GATEKEEPER_CHUNK_SIZE):
        sub_batch = candidates[start : start + FAST_GATEKEEPER_CHUNK_SIZE]
        try:
            raw_reply = gatekeeper.chat(
                system_prompt=TELEGRAPH_TRIAGE_SYSTEM_PROMPT,
                user_prompt=build_triage_user_prompt(sub_batch),
                temperature=0.1,
                enable_thinking=False,
            )
            sub_map = parse_llm_triage_json(raw_reply)
            eval_map.update(sub_map)
        except Exception as exc:
            logger.warning("门卫小批次初筛解析异常（尝试降级主模型兜底）: %s", exc)
            if deep_llm.is_configured() and deep_llm.default_model != gatekeeper.default_model:
                raw_reply = deep_llm.chat(
                    system_prompt=TELEGRAPH_TRIAGE_SYSTEM_PROMPT,
                    user_prompt=build_triage_user_prompt(sub_batch),
                    temperature=0.2,
                )
                eval_map.update(parse_llm_triage_json(raw_reply))

    # 筛选出被免费门卫初判为达到推送门槛（S / A 级）的高潜候选，交由旗舰 DeepSeek 二次终审把关
    high_finalists = [
        r
        for r in candidates
        if (eval_map.get(int(r["id"])) or {}).get("importance") in cfg.telegraph_push_levels
    ]
    need_deep_verify = (
        bool(high_finalists)
        and deep_llm.is_configured()
        and (
            deep_llm.default_model != gatekeeper.default_model
            or deep_llm.base_url != gatekeeper.base_url
        )
    )

    if need_deep_verify:
        logger.info(
            "🔎 触发第二棒总监终审 | model=%s | 复核疑似重磅快讯=%s 条（拦截小模型虚标并深化传导逻辑）",
            deep_llm.default_model,
            len(high_finalists),
        )
        try:
            deep_reply = deep_llm.chat(
                system_prompt=TELEGRAPH_TRIAGE_SYSTEM_PROMPT,
                user_prompt=build_triage_user_prompt(high_finalists),
                temperature=0.2,
            )
            deep_map = parse_llm_triage_json(deep_reply)
            for r in high_finalists:
                rid = int(r["id"])
                if rid in deep_map:
                    eval_map[rid] = deep_map[rid]
        except Exception as exc:
            logger.warning("第二棒终审调用异常，保留第一棒门卫初筛结果: %s", exc)

    return eval_map


def run(
    settings: Settings | None = None,
    *,
    dry_run: bool = False,
    collect_only: bool = False,
) -> str:
    """
    执行单轮 7×24 快讯采集入库、前置向量语义去重与分层过筛推送任务。
    """
    cfg = settings or Settings.from_env()
    repo = NewsRepository(cfg.news_db_path)

    boot_now = datetime.now()
    if boot_now.hour == 3 and boot_now.minute < 10:
        clean_res = repo.cleanup_expired_flashes()
        logger.info(
            "🧹 凌晨自动维护完成 | 清理30天前噪音=%s 条 | 清理1年前B级资讯=%s 条（S/A级永久保留）",
            clean_res["deleted_noise"],
            clean_res["deleted_normal"],
        )

    logger.info("[1/4] 并发采集四源 7×24 原始快讯 (财联社 / 华尔街见闻 / 同花顺 / 富途)...")
    fetched_items = collect_all_telegraphs()
    inserted_rows = repo.insert_new_flashes(fetched_items)
    pending_rows = repo.fetch_pending_new_flashes(limit=60)
    db_stats = repo.get_db_summary()

    logger.info(
        "[2/4] 原始快讯落盘完成 | 本轮抓取=%s 条 | 全新入库=%s 条 | 待前置向量去重=%s 条 | 库累计=%s 条",
        len(fetched_items),
        len(inserted_rows),
        len(pending_rows),
        db_stats["total"],
    )

    if not pending_rows:
        return json.dumps(
            {
                "fetched": len(fetched_items),
                "newly_inserted": 0,
                "unique_candidates": 0,
                "pushed": 0,
                "db_total": db_stats["total"],
            },
            ensure_ascii=False,
            indent=2,
        )

    embed_client = EmbeddingClient(cfg)
    if collect_only:
        # collect-only 仅展示噪音过滤预览，不修改数据库状态也不消耗远端 API
        from agents.telegraph_monitor.filter import is_obvious_market_noise

        would_keep = [
            r for r in pending_rows if not is_obvious_market_noise(r["title"], r["content"], is_vip=bool(r.get("is_vip")))[0]
        ]
        preview = {
            "mode": "collect-only",
            "fetched": len(fetched_items),
            "newly_inserted": len(inserted_rows),
            "pending_total": len(pending_rows),
            "after_noise_filter": len(would_keep),
            "sample_titles": [f"[{r['source_name']}] {r['title']}" for r in would_keep[:8]],
        }
        out = json.dumps(preview, ensure_ascii=False, indent=2)
        print(out)
        return out

    # 核心升级：前置 BAAI/bge-m3 向量化 + 跨源/跨语言同事件余弦语义去重
    llm_candidates, skipped_records = prepare_and_dedup_candidates(
        pending_rows,
        repo,
        embed_client,
    )
    for item_id, skip_reason, drop_vec in skipped_records:
        repo.mark_rule_skipped(item_id, skip_reason, drop_vector=drop_vec)

    logger.info(
        "🧬 向量前置编码与语义去重完成 | 拦截盘口噪音/跨源改写重复=%s 条 | 唯一新事件送审门卫=%s 条",
        len(skipped_records),
        len(llm_candidates),
    )

    if not llm_candidates:
        return json.dumps(
            {
                "fetched": len(fetched_items),
                "newly_inserted": len(inserted_rows),
                "skipped_noise_or_semantic_dup": len(skipped_records),
                "llm_evaluated": 0,
                "pushed": 0,
            },
            ensure_ascii=False,
            indent=2,
        )

    eval_map = _evaluate_with_tiered_models(llm_candidates, cfg)

    alerts_to_push: list[tuple[dict, dict]] = []
    level_counts: dict[str, int] = {"S": 0, "A": 0, "B": 0, "NOISE": 0}

    for row in llm_candidates:
        rid = int(row["id"])
        ev = eval_map.get(rid) or {
            "importance": "B",
            "sentiment": "NEUTRAL",
            "sectors": [],
            "impact_reason": "",
        }
        repo.save_llm_evaluation(
            rid,
            importance=ev["importance"],
            sentiment=ev["sentiment"],
            sectors=ev["sectors"],
            impact_reason=ev["impact_reason"],
        )
        lvl = ev["importance"]
        level_counts[lvl] = level_counts.get(lvl, 0) + 1
        if lvl in cfg.telegraph_push_levels:
            alerts_to_push.append((row, ev))

    logger.info(
        "分层过筛完成 | S级=%s | A级=%s | B级=%s | NOISE=%s | 最终推送候选(%s)=%s 条",
        level_counts.get("S", 0),
        level_counts.get("A", 0),
        level_counts.get("B", 0),
        level_counts.get("NOISE", 0),
        ",".join(cfg.telegraph_push_levels),
        len(alerts_to_push),
    )

    now_dt = datetime.now()
    in_quiet = is_in_quiet_window(now_dt, cfg.quiet_hours_start, cfg.quiet_hours_end)
    pushed_count = 0

    if alerts_to_push:
        holdings = repo.list_holdings()
        alerts_to_push.sort(key=lambda pair: pair[0]["published_at"])
        notifier = None if (dry_run or in_quiet) else FeishuNotifier(cfg)

        for row, ev in alerts_to_push:
            hit_holds = _match_holdings_in_alert(row, ev, holdings)
            card_title, tpl_color, md_body = build_feishu_card_content(row, ev, hit_holds)
            print(f"\n========== {card_title} ==========\n{md_body}\n" + "=" * 48)

            if dry_run:
                logger.info("[4/4] --dry-run 模式：跳过飞书推送 | id=%s", row["id"])
                continue
            if in_quiet:
                logger.info(
                    "[4/4] 🌙 夜间静默时段 (%s~%s)，已存档不推飞书 | id=%s | %s",
                    cfg.quiet_hours_start,
                    cfg.quiet_hours_end,
                    row["id"],
                    card_title,
                )
                continue

            assert notifier is not None
            notifier.send_card(card_title, md_body, header_template=tpl_color)
            repo.mark_pushed(int(row["id"]))
            pushed_count += 1
    else:
        logger.info("[4/4] 本轮无达到 %s 级的突发重磅电报，保持静默不打扰。", "/".join(cfg.telegraph_push_levels))

    return json.dumps(
        {
            "fetched": len(fetched_items),
            "newly_inserted": len(inserted_rows),
            "skipped_noise_or_semantic_dup": len(skipped_records),
            "llm_evaluated": len(llm_candidates),
            "level_counts": level_counts,
            "alerts_matched": len(alerts_to_push),
            "pushed_to_feishu": pushed_count,
            "quiet_mode_active": in_quiet,
        },
        ensure_ascii=False,
        indent=2,
    )
