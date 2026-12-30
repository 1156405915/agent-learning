#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
历史深度长文与高价值快讯 AI 语义向量（BAAI/bge-m3）批量回填脚本（幂等断点续跑 + 礼貌限速）。

核心用途：
  1. 在首次配置 `EMBEDDING_API_KEY` 后，把本地 `data/news.db` 已有的历史深度研报/长文与 7×24 电报一次性补齐语义向量；
  2. 支持与 `scripts/backfill_depth_history.py`（90天历史研报回溯）同时或先后运行，已生成过向量的记录自动跳过（0 重复请求）；
  3. 采用 `float16` L2 归一化压缩存储，每 10,000 条 1024 维向量仅占用约 20MB 磁盘空间。

用法示例：
  # 本地一键回填全部存量长文与高优快讯向量
  .\.venv\Scripts\python.exe scripts\backfill_embeddings.py

  # 服务器 Docker 容器内后台执行
  docker exec -d agents-runner python scripts/backfill_embeddings.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import Settings, get_logger
from core.embedding import EmbeddingClient
from core.storage.news_db import NewsRepository

logger = get_logger("scripts.backfill_embeddings")
_STOP = False


def _on_stop(signum: int, _frame: object) -> None:
    """捕获中断信号，在当前小批次安全写入 SQLite 后退出。"""
    global _STOP
    _STOP = True
    logger.warning("收到中断信号 (%s)，将在当前批次向量落盘后安全退出...", signum)


signal.signal(signal.SIGINT, _on_stop)
signal.signal(signal.SIGTERM, _on_stop)


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持控制每轮批次大小与请求间隔。"""
    parser = argparse.ArgumentParser(description="SQLite 历史深度研报与电报 AI 语义向量批量回填工具")
    parser.add_argument("--depth-batch", type=int, default=20, help="每轮处理的深度长文篇数（默认 20 篇）")
    parser.add_argument("--flash-batch", type=int, default=80, help="每轮处理的快讯条数（默认 80 条）")
    parser.add_argument("--sleep", type=float, default=0.35, help="每批次间的礼貌休眠秒数（默认 0.35s）")
    parser.add_argument(
        "--scored-flashes-only",
        action="store_true",
        help="仅向量化已完成 LLM 定级的快讯（默认同时包含尚未定级的非噪音快讯）",
    )
    return parser.parse_args()


def main() -> None:
    """循环扫描未向量化的深度长文与快讯并分批写入 SQLite，直至全库 100% 覆盖。"""
    args = parse_args()
    cfg = Settings.from_env()
    embed_client = EmbeddingClient(cfg)
    if not embed_client.is_configured():
        logger.error(
            "未检测到有效的 EMBEDDING_API_KEY！请先在 .env 中填入硅基流动等平台的 API Key（默认模型 %s）。",
            cfg.embedding_model,
        )
        sys.exit(1)

    repo = NewsRepository(cfg.news_db_path)
    include_unscored = not args.scored_flashes_only

    init_stats = repo.get_vector_summary(embed_client.model)
    logger.info(
        "🚀 启动 AI 语义向量回填 | model=%s | 深度长文进度=%s/%s (切片=%s) | 快讯进度=%s/%s",
        embed_client.model,
        init_stats["depth_embedded"],
        init_stats["depth_total"],
        init_stats["depth_chunks"],
        init_stats["flash_embedded"],
        init_stats["flash_eligible"],
    )

    round_no = 0
    while not _STOP:
        round_no += 1
        res = repo.embed_pending_records(
            embed_client,
            depth_limit=args.depth_batch,
            flash_limit=args.flash_batch,
            include_unscored_flashes=include_unscored,
        )
        if res["embedded_articles"] == 0 and res["embedded_flashes"] == 0:
            break

        cur_stats = repo.get_vector_summary(embed_client.model)
        logger.info(
            "[第 %s 批] 新增向量化：长文 +%s 篇 (+%s 切片)，快讯 +%s 条 ｜ 累计总进度：长文 %s/%s，快讯 %s/%s",
            round_no,
            res["embedded_articles"],
            res["embedded_chunks"],
            res["embedded_flashes"],
            cur_stats["depth_embedded"],
            cur_stats["depth_total"],
            cur_stats["flash_embedded"],
            cur_stats["flash_eligible"],
        )
        if args.sleep > 0 and not _STOP:
            time.sleep(args.sleep)

    final_stats = repo.get_vector_summary(embed_client.model)
    logger.info(
        "✅ 向量回填结束 | model=%s | 深度长文已覆盖 %s/%s 篇 (共 %s 条语义切片) | 快讯已覆盖 %s/%s 条",
        embed_client.model,
        final_stats["depth_embedded"],
        final_stats["depth_total"],
        final_stats["depth_chunks"],
        final_stats["flash_embedded"],
        final_stats["flash_eligible"],
    )


if __name__ == "__main__":
    main()
