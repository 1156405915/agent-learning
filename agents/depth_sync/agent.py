"""
三大免费深度投研长文每小时增量同步与前置段落向量化 Agent 主流程模块。
职责：
  1. 每小时（`0 * * * *`）自动增量拉取【东财券商行业研报 + 第一财经产业长文 + 华尔街见闻免费深度】；
  2. 100% 纯净原文落盘至 SQLite `depth_articles` 表（不做二手预修饰，零 FTS5 冗余分词表），并同步切片生成 `BAAI/bge-m3` 语义向量；
  3. 自动识别标记《追风交易台》与高盛/大摩/瑞银等外资大行研报原文（`is_trading_desk=1`，永久保留），供飞书与量化策略按需反向调取一手原文。
"""

from __future__ import annotations

from datetime import datetime
import json

from agents.depth_sync.collector import collect_incremental_depth_articles
from core.config import Settings, get_logger
from core.embedding import EmbeddingClient
from core.storage.news_db import NewsRepository

logger = get_logger("agents.depth_sync")


def run(
    settings: Settings | None = None,
    *,
    dry_run: bool = False,
    collect_only: bool = False,
) -> str:
    """
    执行单轮三源深度长文增量同步与 FTS5 索引构建。
    注：本任务本身即为 0 Token 纯数据入库任务，默认静默囤粮不主动打扰飞书。
    """
    cfg = settings or Settings.from_env()
    repo = NewsRepository(cfg.news_db_path)

    # 每日凌晨 03:00 窗口顺带清理超过 540 天的超期普通长文（《追风交易台》精品永久保留）
    now_dt = datetime.now()
    if now_dt.hour == 3:
        cleaned = repo.cleanup_expired_depth_articles(keep_days=540)
        if cleaned > 0:
            logger.info("🧹 深度长文库定期轮转清理完成：移除超期长文 %s 篇", cleaned)

    logger.info("[1/2] 开始增量扫描三大深度信源 (东财行业研报 / 第一财经深度 / 华尔街见闻深度)...")
    new_items = collect_incremental_depth_articles(repo)

    if collect_only and dry_run:
        # 仅查看抓取预览不落库
        preview = {
            "fetched_new": len(new_items),
            "sample_titles": [f"[{x.source_name}] {x.title} ({len(x.content)}字)" for x in new_items[:10]],
        }
        return json.dumps(preview, ensure_ascii=False, indent=2)

    inserted = repo.insert_depth_articles(new_items)
    stats = repo.get_depth_summary()
    desk_hits = [x for x in inserted if x["is_trading_desk"]]

    # 若已配置 EMBEDDING_API_KEY，自动对本轮新增及近期未向量化长文补齐 BAAI/bge-m3 语义切片向量
    vec_res = {"embedded_articles": 0, "embedded_chunks": 0}
    embed_client = EmbeddingClient(cfg)
    if embed_client.is_configured():
        try:
            vec_res = repo.embed_pending_records(
                embed_client,
                depth_limit=max(len(inserted), 50),
                flash_limit=0,
            )
            if vec_res["embedded_articles"] > 0:
                logger.info(
                    "🧠 深度长文增量向量化完成 | model=%s | 新增向量化=%s 篇 (%s 个语义切片)",
                    embed_client.model,
                    vec_res["embedded_articles"],
                    vec_res["embedded_chunks"],
                )
        except Exception as exc:
            logger.warning("深度长文增量向量化暂跳过（不影响正文入库，下轮自动补齐）: %s", exc)

    logger.info(
        "[2/2] 深度长文同步与索引更新完成 | 本轮新增=%s 篇 (其中追风交易台/外资研报=%s 篇) | 历史库累计=%s 篇",
        len(inserted),
        len(desk_hits),
        stats["total"],
    )

    result = {
        "newly_inserted": len(inserted),
        "new_trading_desk_count": len(desk_hits),
        "new_trading_desk_titles": [x["title"] for x in desk_hits],
        "newly_embedded_articles": vec_res["embedded_articles"],
        "db_depth_stats": stats,
    }
    out = json.dumps(result, ensure_ascii=False, indent=2)
    print("\n========== 深度投研长文增量同步摘要 ==========\n")
    print(out)
    print("\n==============================================\n")
    return out
