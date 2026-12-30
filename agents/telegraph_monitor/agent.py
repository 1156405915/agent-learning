"""
7×24 新闻采集入库 + 突发重磅电报推送 Agent 主流程编排模块。
职责：
  串联「三源并发采集 -> SQLite 指纹去重全量落盘 -> 本地规则初筛与跨平台近似防重 ->
  DeepSeek 批量投研定级回写数据库 -> 夜间免打扰检查 -> S/A 级飞书彩色卡片推送」完整闭环。
"""

from __future__ import annotations

from datetime import datetime
import json

from agents.telegraph_monitor.collector import collect_all_telegraphs
from agents.telegraph_monitor.filter import filter_batch_for_llm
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


def is_in_quiet_window(now_dt: datetime, quiet_start: str, quiet_end: str) -> bool:
    """
    判断当前时间是否处于夜间完全静默免打扰时段（如 '23:30' ~ '07:30' 跨零点区间）。
    若静默起止时间为空或相等，则视为不启用静默。
    """
    if not quiet_start or not quiet_end or quiet_start == quiet_end:
        return False
    cur_hm = now_dt.strftime("%H:%M")
    if quiet_start > quiet_end:
        # 跨午夜区间（例如 23:30 ~ 次日 07:30）
        return cur_hm >= quiet_start or cur_hm < quiet_end
    return quiet_start <= cur_hm < quiet_end


# 飞书交互卡片内直接展示的电报原文最大字数（98% 的财经电报在 900 字以内，设 1200 字可确保绝大部分电报完整展示不截断）
MAX_CARD_CONTENT_CHARS = 1200


def build_feishu_card_content(row: dict, eval_info: dict) -> tuple[str, str, str]:
    """
    构建 S/A 级重磅电报的飞书彩色卡片标题、头部模板色与 Markdown 正文。
    输出:
      (card_title, header_template, markdown_body)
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
    snippet = (full_text[:MAX_CARD_CONTENT_CHARS] + "…（长文已节选，请点下方链接读全文）") if is_truncated else full_text

    lines = [
        f"**📡 信息来源**：{row['source_name']} ｜ `{row['published_at']}`",
        f"**🧭 多空定调**：{sent_label}",
        f"**🎯 映射板块**：{sector_tags}",
        f"**💡 传导逻辑**：{reason}",
        "---",
        f"**📰 电报全文**：\n{snippet}",
    ]
    if row.get("url"):
        lines.append(f"\n[🔗 点击打开 {row['source_name']} 官方原文]({row['url']})")

    return card_title, header_template, "\n".join(lines)


def run(
    settings: Settings | None = None,
    *,
    dry_run: bool = False,
    collect_only: bool = False,
) -> str:
    """
    执行单轮 7×24 快讯采集入库与重磅电报推送任务。
    输入:
      settings: 全局配置对象（默认从 .env 加载）
      dry_run: 为 True 时正常入库并调用大模型定级打印卡片预览，但跳过飞书真实推送
      collect_only: 为 True 时仅执行四源采集、入库去重与本地规则初筛测试，不调大模型与飞书
    输出:
      本轮运行摘要 JSON 字符串。
    """
    cfg = settings or Settings.from_env()
    repo = NewsRepository(cfg.news_db_path)

    # 每日凌晨 03:00~03:09 夜间空闲窗口自动执行一次分级过期瘦身与 WAL 日志截断，实现零人工运维
    boot_now = datetime.now()
    if boot_now.hour == 3 and boot_now.minute < 10:
        clean_res = repo.cleanup_expired_flashes()
        logger.info(
            "🧹 凌晨自动维护完成 | 清理30天前噪音=%s 条 | 清理1年前B级资讯=%s 条（S/A级精华永久保留）",
            clean_res["deleted_noise"],
            clean_res["deleted_normal"],
        )

    logger.info("[1/4] 开始并发采集 7×24 全球快讯 (财联社 / 华尔街见闻 / 同花顺 / 富途)...")
    fetched_items = collect_all_telegraphs()
    inserted_rows = repo.insert_new_flashes(fetched_items)
    # 同时捞取此前仅入库但尚未完成评级（filter_status='NEW'）的遗留记录，防止 --collect-only 后漏评
    pending_rows = repo.fetch_pending_new_flashes(limit=60)
    db_stats = repo.get_db_summary()

    logger.info(
        "[2/4] 入库去重完成 | 本轮抓取=%s 条 | 全新入库=%s 条 | 待初筛处理=%s 条 | 历史库总计=%s 条",
        len(fetched_items),
        len(inserted_rows),
        len(pending_rows),
        db_stats["total"],
    )

    if not pending_rows:
        summary = {
            "fetched": len(fetched_items),
            "newly_inserted": 0,
            "llm_candidates": 0,
            "pushed": 0,
            "db_total": db_stats["total"],
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)

    recent_high_texts = repo.get_recent_pushed_or_high_texts(hours=4)
    llm_candidates, skipped_list = filter_batch_for_llm(pending_rows, recent_high_texts)

    if collect_only:
        preview = {
            "mode": "collect-only (未修改待评状态，下次正式运行仍可评级)",
            "fetched": len(fetched_items),
            "newly_inserted": len(inserted_rows),
            "pending_total": len(pending_rows),
            "would_pass_to_llm_count": len(llm_candidates),
            "would_skip_by_rule_count": len(skipped_list),
            "sample_candidates": [
                {"id": r["id"], "source": r["source_name"], "time": r["published_at"], "title": r["title"]}
                for r in llm_candidates[:8]
            ],
            "sample_skipped": [
                {"id": sid, "reason": rsn}
                for sid, rsn in skipped_list[:8]
            ],
        }
        out = json.dumps(preview, ensure_ascii=False, indent=2)
        print("\n========== 快讯采集与本地初筛预览（collect-only） ==========\n")
        print(out)
        print("\n============================================================\n")
        return out

    # 正式模式下将本地规则拦截的噪音标记为 RULE_SKIPPED，避免下一轮重复扫描
    for item_id, skip_reason in skipped_list:
        repo.mark_rule_skipped(item_id, skip_reason)

    logger.info(
        "本地零成本初筛完成 | 拦截噪音/重复=%s 条 | 放行高潜快讯送审 LLM=%s 条",
        len(skipped_list),
        len(llm_candidates),
    )

    if not llm_candidates:
        return json.dumps(
            {
                "fetched": len(fetched_items),
                "newly_inserted": len(inserted_rows),
                "rule_skipped": len(skipped_list),
                "llm_candidates": 0,
                "pushed": 0,
            },
            ensure_ascii=False,
            indent=2,
        )

    logger.info("[3/4] 正在调用大模型 (%s) 批量定级与推演受影响 A 股板块...", cfg.llm_model)
    llm = LLMClient(cfg)
    raw_reply = llm.chat(
        system_prompt=TELEGRAPH_TRIAGE_SYSTEM_PROMPT,
        user_prompt=build_triage_user_prompt(llm_candidates),
        temperature=0.2,
    )
    eval_map = parse_llm_triage_json(raw_reply)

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
        "大模型定级入库完成 | S级=%s | A级=%s | B级=%s | NOISE=%s | 命中推送门槛(%s)=%s 条",
        level_counts.get("S", 0),
        level_counts.get("A", 0),
        level_counts.get("B", 0),
        level_counts.get("NOISE", 0),
        ",".join(cfg.telegraph_push_levels),
        len(alerts_to_push),
    )

    # 对本轮刚完成大模型板块推演的非噪音电报，同步生成 BAAI/bge-m3 语义向量（融合受影响板块与传导逻辑）
    embed_client = EmbeddingClient(cfg)
    if embed_client.is_configured():
        try:
            vec_res = repo.embed_pending_records(
                embed_client,
                depth_limit=0,
                flash_limit=80,
                include_unscored_flashes=False,
            )
            if vec_res["embedded_flashes"] > 0:
                logger.info(
                    "🧠 高价值电报增量向量化完成 | model=%s | 新增向量=%s 条",
                    embed_client.model,
                    vec_res["embedded_flashes"],
                )
        except Exception as exc:
            logger.warning("电报增量向量化暂跳过（不影响告警推送，下轮自动补齐）: %s", exc)

    now_dt = datetime.now()
    in_quiet = is_in_quiet_window(now_dt, cfg.quiet_hours_start, cfg.quiet_hours_end)
    pushed_count = 0

    if alerts_to_push:
        # 按发布时间升序推送，符合人类阅读时间线
        alerts_to_push.sort(key=lambda pair: pair[0]["published_at"])
        notifier = None if (dry_run or in_quiet) else FeishuNotifier(cfg)

        for row, ev in alerts_to_push:
            card_title, tpl_color, md_body = build_feishu_card_content(row, ev)
            print(f"\n========== {card_title} ==========\n{md_body}\n" + "=" * 48)

            if dry_run:
                logger.info("[4/4] --dry-run 模式：跳过飞书推送 | id=%s", row["id"])
                continue
            if in_quiet:
                logger.info(
                    "[4/4] 🌙 当前处于夜间完全静默时段 (%s~%s)，已入库归档不推飞书 | id=%s | %s",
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

    result_summary = {
        "fetched": len(fetched_items),
        "newly_inserted": len(inserted_rows),
        "rule_skipped": len(skipped_list),
        "llm_evaluated": len(llm_candidates),
        "level_counts": level_counts,
        "alerts_matched": len(alerts_to_push),
        "pushed_to_feishu": pushed_count,
        "quiet_mode_active": in_quiet,
    }
    return json.dumps(result_summary, ensure_ascii=False, indent=2)
