"""
SQLite 纯净原始事实与 AI 语义向量统一仓储模块（WAL 并发读写模式）。
核心设计哲学（Raw Data First & Vector-First）：
  1. 底表只存储 100% 零失真的原始新闻/深度研报事实与 L2 归一化的 `BAAI/bge-m3` float16 原始向量，
     彻底摒弃冗余的 FTS5 单字分词影子表与过度的大模型二手预修饰标签（节省 30%~40% 磁盘空间）；
  2. 支持【向量前置（Vector-First）】：快讯入库第一时间编码原始向量，与近期向量矩阵做余弦比对识别跨平台/跨语言同事件改写重复；
  3. 业务与量化策略层按需通过 NumPy 流式矩阵余弦检索（辅以毫秒级原生 SQL 精确股票代码提权与同题多样性去重）反向拉取一手原文。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:
    from core.embedding import EmbeddingClient

# 匹配常见快讯前缀（如“财联社12月24日电，”、“【标题】”）以便生成稳定的同源内容去重指纹
_PREFIX_CLEAN_RE = re.compile(
    r"^(?:【[^】]{1,60}】\s*)?(?:财联社|同花顺|新浪财经|富途资讯|华尔街见闻)?\d{0,2}月?\d{0,2}日?(?:电|讯)[，,：:\s]*"
)
_NON_WORD_RE = re.compile(r"\s+")
# 提取查询中的精确证券代码或英文芯片/技术型号（如 301536、515880、HBM3e、NVDA）
_EXACT_CODE_OR_TICKER_RE = re.compile(r"[a-zA-Z0-9]{2,}")
_CLEAN_TOKENS_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[a-zA-Z0-9]{2,}")


@dataclass(frozen=True)
class DepthArticleItem:
    """标准化后的单篇深度投研长文/券商研报原始事实传输对象。"""

    source: str               # 源短标识：em_report / yicai / wscn_depth
    source_name: str          # 源中文名：东财行业研报 / 第一财经深度 / 华尔街见闻深度
    category: str             # 源站原始行业或栏目分类
    author_or_org: str        # 券商研究所或作者名称（如 山西证券 / 追风交易台）
    title: str                # 原始完整标题
    content: str              # 清洗 HTML 后的完整纯文本原文
    url: str                  # 官方网页原文唯一链接（去重主键）
    pdf_url: str              # 券商原版 PDF 下载链接（非研报为空字符串）
    published_at: str         # 发布时间（YYYY-MM-DD HH:MM:SS）
    is_trading_desk: bool = False  # 是否为《追风交易台》或外资大行研报原文拆解（永久保留标记）


@dataclass(frozen=True)
class FlashNewsItem:
    """标准化后的单条 7×24 财经快讯原始事实传输对象。"""

    source: str          # 源短标识：cls / wscn / ths / futu
    source_name: str     # 源中文名：财联社电报 / 华尔街见闻 / 同花顺快讯 / 富途全球快讯
    title: str           # 快讯原始标题（无标题源提取首句）
    content: str         # 快讯完整原始正文
    url: str             # 官方原文链接
    published_at: str    # 发布时间（YYYY-MM-DD HH:MM:SS）
    is_vip: bool = False # 是否为源平台官方编辑室标红加粗重点快讯


def build_dedup_hash(source: str, title: str, content: str) -> str:
    """
    对快讯正文去除报头与空白后计算 SHA1 唯一指纹，防止同一平台列表滚动刷新时重复入库。
    """
    core_text = content.strip() or title.strip()
    core_text = _PREFIX_CLEAN_RE.sub("", core_text)
    core_text = _NON_WORD_RE.sub("", core_text)
    raw_key = f"{source}:{core_text[:240]}"
    return hashlib.sha1(raw_key.encode("utf-8")).hexdigest()


def _quick_title_overlap(title_a: str, title_b: str) -> float:
    """计算两条命中结果标题的双字重合率，用于飞书问答召回阶段的同题改写稿多样性去重。"""
    ca = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9]", "", title_a).lower()
    cb = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9]", "", title_b).lower()
    if len(ca) < 4 or len(cb) < 4:
        return 1.0 if ca == cb else 0.0
    sa = {ca[i : i + 2] for i in range(len(ca) - 1)}
    sb = {cb[i : i + 2] for i in range(len(cb) - 1)}
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def _dedup_diverse_hits(items: list[dict], limit: int, max_title_overlap: float = 0.62) -> list[dict]:
    """
    对向量召回的高分列表执行多样性去重（轻量 MMR）：
    剔除多家媒体转述同一报告/同一快讯的重复项，把宝贵的大模型上下文留给不同角度的一手原文。
    """
    selected: list[dict] = []
    for item in items:
        t = item.get("title") or ""
        if any(_quick_title_overlap(t, prev.get("title") or "") >= max_title_overlap for prev in selected):
            continue
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


class NewsRepository:
    """
    基于 SQLite3 (WAL 模式) 的纯净原始新闻与 float16 语义向量仓储类。
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """建立带 WAL 并发模式与行字典工厂的数据库连接上下文，自动提交或回滚事务。"""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """初始化原始快讯表、深度长文表、个人持仓表及双向量索引表，并自动清理废弃的旧版 FTS5 影子表。"""
        with self._connect() as conn:
            conn.executescript(
                """
                -- 7×24 原始财经快讯表（保留完整采集原文与轻量推送审计状态）
                CREATE TABLE IF NOT EXISTS news_flashes (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_hash      TEXT NOT NULL UNIQUE,
                    source          TEXT NOT NULL,
                    source_name     TEXT NOT NULL,
                    title           TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    url             TEXT NOT NULL DEFAULT '',
                    published_at    TEXT NOT NULL,
                    filter_status   TEXT NOT NULL DEFAULT 'NEW',       -- NEW 待处理 / RULE_SKIPPED 噪音或语义重复跳过 / LLM_SCORED 已过筛
                    skip_reason     TEXT NOT NULL DEFAULT '',
                    importance      TEXT NOT NULL DEFAULT '',          -- S / A / B / NOISE
                    sentiment       TEXT NOT NULL DEFAULT '',          -- BULL / BEAR / NEUTRAL
                    sectors_json    TEXT NOT NULL DEFAULT '[]',        -- 仅 S/A 级推送卡片辅助阅读展示
                    impact_reason   TEXT NOT NULL DEFAULT '',          -- 仅 S/A 级推送卡片辅助阅读展示
                    is_pushed       INTEGER NOT NULL DEFAULT 0,
                    pushed_at       TEXT NOT NULL DEFAULT '',
                    is_vip          INTEGER NOT NULL DEFAULT 0,
                    created_at      TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_news_flashes_created_at
                    ON news_flashes(created_at);
                CREATE INDEX IF NOT EXISTS idx_news_flashes_status
                    ON news_flashes(filter_status);
                CREATE INDEX IF NOT EXISTS idx_news_flashes_pushed
                    ON news_flashes(is_pushed, created_at);
                CREATE INDEX IF NOT EXISTS idx_news_flashes_importance
                    ON news_flashes(importance, published_at);

                -- 个人持仓表
                CREATE TABLE IF NOT EXISTS portfolio_holdings (
                    code         TEXT PRIMARY KEY,
                    name         TEXT NOT NULL DEFAULT '',
                    shares       INTEGER NOT NULL DEFAULT 1000,
                    cost_price   REAL NOT NULL DEFAULT 0.0,
                    updated_at   TEXT NOT NULL
                );

                -- 三源深度投研长文原始事实表（100% 纯净原文 + PDF 链接，不做任何二手修饰）
                CREATE TABLE IF NOT EXISTS depth_articles (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    url             TEXT NOT NULL UNIQUE,
                    source          TEXT NOT NULL,
                    source_name     TEXT NOT NULL,
                    category        TEXT NOT NULL DEFAULT '',
                    author_or_org   TEXT NOT NULL DEFAULT '',
                    title           TEXT NOT NULL,
                    content         TEXT NOT NULL,
                    pdf_url         TEXT NOT NULL DEFAULT '',
                    char_count      INTEGER NOT NULL DEFAULT 0,
                    is_trading_desk INTEGER NOT NULL DEFAULT 0,
                    published_at    TEXT NOT NULL,
                    created_at      TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_depth_articles_pub
                    ON depth_articles(published_at DESC);
                CREATE INDEX IF NOT EXISTS idx_depth_articles_source
                    ON depth_articles(source, published_at DESC);
                CREATE INDEX IF NOT EXISTS idx_depth_articles_desk
                    ON depth_articles(is_trading_desk, published_at DESC);

                -- 深度长文原始段落语义向量表（float16 L2 归一化，供 NumPy 毫秒级余弦检索一手原文段落）
                CREATE TABLE IF NOT EXISTS depth_article_vectors (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    article_id  INTEGER NOT NULL,
                    chunk_idx   INTEGER NOT NULL,
                    chunk_text  TEXT NOT NULL,
                    model       TEXT NOT NULL,
                    dim         INTEGER NOT NULL,
                    embedding   BLOB NOT NULL,
                    created_at  TEXT NOT NULL,
                    UNIQUE(article_id, chunk_idx, model)
                );
                CREATE INDEX IF NOT EXISTS idx_depth_vec_model_dim
                    ON depth_article_vectors(model, dim);
                CREATE INDEX IF NOT EXISTS idx_depth_vec_article
                    ON depth_article_vectors(article_id);

                -- 7×24 财经电报原始语义向量表（前置编码原文向量，同时服务于跨源同事件语义去重与历史检索）
                CREATE TABLE IF NOT EXISTS news_flash_vectors (
                    flash_id    INTEGER NOT NULL,
                    model       TEXT NOT NULL,
                    dim         INTEGER NOT NULL,
                    embedding   BLOB NOT NULL,
                    created_at  TEXT NOT NULL,
                    PRIMARY KEY (flash_id, model)
                );
                CREATE INDEX IF NOT EXISTS idx_flash_vec_model_dim
                    ON news_flash_vectors(model, dim);

                -- 架构瘦身：自动移除旧版冗余的 FTS5 单字分词虚拟表，释放空间供 SQLite 向量页直接复用
                DROP TABLE IF EXISTS news_flashes_fts;
                DROP TABLE IF EXISTS depth_articles_fts;
                """
            )
            try:
                conn.execute("ALTER TABLE news_flashes ADD COLUMN is_vip INTEGER NOT NULL DEFAULT 0;")
            except sqlite3.OperationalError:
                pass

    # ==================== 7×24 原始快讯入库与前置向量语义去重支持 ====================

    def insert_new_flashes(self, items: list[FlashNewsItem]) -> list[dict]:
        """批量幂等写入采集到的原始快讯，仅返回本轮首次落库的记录列表。"""
        if not items:
            return []

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        newly_inserted: list[dict] = []

        with self._connect() as conn:
            for item in items:
                d_hash = build_dedup_hash(item.source, item.title, item.content)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO news_flashes (
                        dedup_hash, source, source_name, title, content,
                        url, published_at, filter_status, is_vip, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'NEW', ?, ?)
                    """,
                    (
                        d_hash,
                        item.source,
                        item.source_name,
                        item.title.strip(),
                        item.content.strip(),
                        item.url.strip(),
                        item.published_at,
                        1 if item.is_vip else 0,
                        now_str,
                    ),
                )
                if cur.rowcount == 1 and cur.lastrowid is not None:
                    newly_inserted.append({
                        "id": int(cur.lastrowid),
                        "dedup_hash": d_hash,
                        "source": item.source,
                        "source_name": item.source_name,
                        "title": item.title.strip(),
                        "content": item.content.strip(),
                        "url": item.url.strip(),
                        "published_at": item.published_at,
                        "is_vip": 1 if item.is_vip else 0,
                    })

        return newly_inserted

    def fetch_pending_new_flashes(self, limit: int = 60) -> list[dict]:
        """查询库中状态仍为 NEW 的待过筛原始快讯。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, dedup_hash, source, source_name, title, content, url, published_at, is_vip
                FROM news_flashes
                WHERE filter_status = 'NEW'
                ORDER BY published_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_flash_vectors_batch(
        self,
        model: str,
        items: list[tuple[int, bytes, int]],
    ) -> None:
        """
        【向量前置】在快讯刚通过极简盘口噪音过滤后，第一时间将原始文本向量批量落盘。
        既作为当前批次跨源语义去重的依据，也让新入库快讯 0 延迟可被飞书与策略检索。
        """
        if not items:
            return
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO news_flash_vectors (
                    flash_id, model, dim, embedding, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [(int(fid), model, int(dim), vec_bytes, now_str) for fid, vec_bytes, dim in items],
            )

    def get_recent_flash_vectors(
        self,
        model: str,
        dim: int,
        *,
        hours: int = 8,
        exclude_ids: set[int] | None = None,
        limit: int = 300,
    ) -> list[dict]:
        """
        读取最近 N 小时内已入库的有效快讯及其 float16 向量（排除当前待检批次自身与已被判重丢弃的记录），
        供 `telegraph_monitor` 前置执行 <1ms 的跨平台/跨语言同事件余弦相似度去重。
        """
        cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        excl = exclude_ids or set()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.id, f.source_name, f.title, f.content, v.embedding
                FROM news_flash_vectors v
                JOIN news_flashes f ON f.id = v.flash_id
                WHERE v.model = ?
                  AND v.dim = ?
                  AND f.created_at >= ?
                  AND f.filter_status != 'RULE_SKIPPED'
                ORDER BY f.id DESC
                LIMIT ?
                """,
                (model, dim, cutoff, limit),
            ).fetchall()
            expected_len = dim * 2
            return [
                dict(r)
                for r in rows
                if int(r["id"]) not in excl and len(r["embedding"]) == expected_len
            ]

    def mark_rule_skipped(self, item_id: int, reason: str, *, drop_vector: bool = False) -> None:
        """
        将命中盘口流水账或前置向量跨源语义重复的快讯标记为 RULE_SKIPPED。
        若 `drop_vector=True`（如确认是同事件换词重复稿），同步移除其冗余向量，保持检索库纯净无重复。
        """
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE news_flashes
                SET filter_status = 'RULE_SKIPPED', skip_reason = ?
                WHERE id = ?
                """,
                (reason[:120], item_id),
            )
            if drop_vector:
                conn.execute("DELETE FROM news_flash_vectors WHERE flash_id = ?", (item_id,))

    def save_llm_evaluation(
        self,
        item_id: int,
        *,
        importance: str,
        sentiment: str,
        sectors: list[str],
        impact_reason: str,
    ) -> None:
        """回写门卫/终审模型对快讯的报警级别（若被判为 NOISE 噪音则顺带清除其向量不占检索空间）。"""
        imp_clean = importance.upper().strip()
        sectors_str = json.dumps(sectors, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE news_flashes
                SET filter_status = 'LLM_SCORED',
                    importance = ?,
                    sentiment = ?,
                    sectors_json = ?,
                    impact_reason = ?
                WHERE id = ?
                """,
                (
                    imp_clean,
                    sentiment.upper().strip(),
                    sectors_str,
                    impact_reason.strip(),
                    item_id,
                ),
            )
            if imp_clean == "NOISE":
                conn.execute("DELETE FROM news_flash_vectors WHERE flash_id = ?", (item_id,))

    def mark_pushed(self, item_id: int) -> None:
        """记录该条重磅快讯已推送飞书。"""
        pushed_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                "UPDATE news_flashes SET is_pushed = 1, pushed_at = ? WHERE id = ?",
                (pushed_ts, item_id),
            )

    def get_recent_pushed_or_high_texts(self, hours: int = 6) -> list[str]:
        """读取最近 N 小时内已入库的有效快讯原文（作为未配向量密钥时的本地字面防重降级兜底）。"""
        cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT title, content
                FROM news_flashes
                WHERE created_at >= ?
                  AND (is_pushed = 1 OR importance IN ('S', 'A', 'B'))
                ORDER BY id DESC
                LIMIT 120
                """,
                (cutoff,),
            ).fetchall()
            return [f"{r['title']} {r['content']}" for r in rows]

    def get_recent_high_value_flashes(
        self,
        hours: int = 24,
        levels: tuple[str, ...] = ("S", "A", "B"),
    ) -> list[dict]:
        """按时间范围读取近期非噪音原始快讯。"""
        cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        placeholders = ",".join("?" for _ in levels)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, source_name, title, content, url, published_at,
                       importance, sentiment, sectors_json, impact_reason, is_pushed
                FROM news_flashes
                WHERE created_at >= ?
                  AND importance IN ({placeholders})
                ORDER BY published_at DESC
                """,
                (cutoff, *levels),
            ).fetchall()
            res = []
            for r in rows:
                d = dict(r)
                try:
                    d["sectors"] = json.loads(d.get("sectors_json") or "[]")
                except json.JSONDecodeError:
                    d["sectors"] = []
                res.append(d)
            return res

    def get_db_summary(self) -> dict[str, int]:
        """统计当前快讯库总条数、已过筛数与已推送数。"""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM news_flashes").fetchone()[0]
            scored = conn.execute(
                "SELECT COUNT(*) FROM news_flashes WHERE filter_status = 'LLM_SCORED'"
            ).fetchone()[0]
            pushed = conn.execute(
                "SELECT COUNT(*) FROM news_flashes WHERE is_pushed = 1"
            ).fetchone()[0]
            return {"total": int(total), "scored": int(scored), "pushed": int(pushed)}

    def cleanup_expired_flashes(
        self,
        *,
        noise_keep_days: int = 30,
        normal_keep_days: int = 365,
    ) -> dict[str, int]:
        """按价值分级自动清理超期快讯与孤儿向量，并执行 WAL 截断回收磁盘。"""
        now_dt = datetime.now()
        noise_cutoff = (now_dt - timedelta(days=noise_keep_days)).strftime("%Y-%m-%d %H:%M:%S")
        normal_cutoff = (now_dt - timedelta(days=normal_keep_days)).strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            cur_noise = conn.execute(
                """
                DELETE FROM news_flashes
                WHERE created_at < ?
                  AND is_pushed = 0
                  AND (filter_status = 'RULE_SKIPPED' OR importance = 'NOISE')
                """,
                (noise_cutoff,),
            )
            deleted_noise = int(cur_noise.rowcount or 0)

            cur_normal = conn.execute(
                """
                DELETE FROM news_flashes
                WHERE created_at < ?
                  AND is_pushed = 0
                  AND importance = 'B'
                """,
                (normal_cutoff,),
            )
            deleted_normal = int(cur_normal.rowcount or 0)

            if deleted_noise > 0 or deleted_normal > 0:
                conn.execute(
                    "DELETE FROM news_flash_vectors WHERE flash_id NOT IN (SELECT id FROM news_flashes);"
                )

        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

        return {"deleted_noise": deleted_noise, "deleted_normal": deleted_normal}

    # ==================== 个人持仓管理 ====================

    def upsert_holding(self, code: str, name: str, shares: int, cost_price: float) -> None:
        """新增或更新单只持仓标的。"""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_code = code.strip().zfill(6)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_holdings (code, name, shares, cost_price, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code) DO UPDATE SET
                    name = excluded.name,
                    shares = excluded.shares,
                    cost_price = excluded.cost_price,
                    updated_at = excluded.updated_at
                """,
                (clean_code, name.strip(), int(shares), float(cost_price), now_str),
            )

    def remove_holding(self, code: str) -> bool:
        """移除指定持仓证券代码。"""
        clean_code = code.strip().zfill(6)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM portfolio_holdings WHERE code = ?", (clean_code,))
            return (cur.rowcount or 0) > 0

    def list_holdings(self) -> list[dict]:
        """按更新时间倒序读取当前全部持仓。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT code, name, shares, cost_price, updated_at FROM portfolio_holdings ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_news_context(self, limit: int = 20) -> list[dict]:
        """读取最新入库的非噪音原始快讯，作为宽泛市场提问的实时背景兜底。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source_name, title, content, url, published_at, importance
                FROM news_flashes
                WHERE filter_status != 'RULE_SKIPPED'
                  AND importance != 'NOISE'
                ORDER BY published_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ==================== 三源深度长文纯净入库 ====================

    def filter_unseen_depth_urls(self, candidate_urls: list[str]) -> set[str]:
        """批量比对候选文章 URL，仅返回尚未入库的全新 URL 集合。"""
        clean_urls = [u.strip() for u in candidate_urls if u and u.strip()]
        if not clean_urls:
            return set()
        placeholders = ",".join("?" for _ in clean_urls)
        with self._connect() as conn:
            existing = {
                r[0]
                for r in conn.execute(
                    f"SELECT url FROM depth_articles WHERE url IN ({placeholders})",
                    clean_urls,
                ).fetchall()
            }
        return set(clean_urls) - existing

    def insert_depth_articles(self, items: list[DepthArticleItem]) -> list[dict]:
        """批量幂等写入 100% 纯净深度长文/券商研报原文（零 FTS5 分词开销）。"""
        if not items:
            return []

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        inserted: list[dict] = []

        with self._connect() as conn:
            for item in items:
                clean_url = item.url.strip()
                clean_title = item.title.strip()
                clean_content = item.content.strip()
                if not clean_url or not clean_title or not clean_content:
                    continue

                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO depth_articles (
                        url, source, source_name, category, author_or_org,
                        title, content, pdf_url, char_count, is_trading_desk,
                        published_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_url,
                        item.source,
                        item.source_name,
                        item.category.strip(),
                        item.author_or_org.strip(),
                        clean_title,
                        clean_content,
                        item.pdf_url.strip(),
                        len(clean_content),
                        1 if item.is_trading_desk else 0,
                        item.published_at,
                        now_str,
                    ),
                )
                if cur.rowcount == 1 and cur.lastrowid is not None:
                    inserted.append({
                        "id": int(cur.lastrowid),
                        "source": item.source,
                        "source_name": item.source_name,
                        "category": item.category,
                        "author_or_org": item.author_or_org,
                        "title": clean_title,
                        "url": clean_url,
                        "pdf_url": item.pdf_url,
                        "char_count": len(clean_content),
                        "is_trading_desk": item.is_trading_desk,
                        "published_at": item.published_at,
                    })

        return inserted

    def get_depth_summary(self) -> dict[str, int]:
        """统计深度长文库总篇数、追风交易台/外资研报篇数及各源分布。"""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM depth_articles").fetchone()[0]
            desk = conn.execute(
                "SELECT COUNT(*) FROM depth_articles WHERE is_trading_desk = 1"
            ).fetchone()[0]
            by_src = {
                r[0]: int(r[1])
                for r in conn.execute(
                    "SELECT source_name, COUNT(*) FROM depth_articles GROUP BY source_name"
                ).fetchall()
            }
            return {"total": int(total), "trading_desk": int(desk), **by_src}

    def cleanup_expired_depth_articles(self, keep_days: int = 540) -> int:
        """清理超期普通长文及对应向量切片（《追风交易台》与外资研报永久保留）。"""
        cutoff = (datetime.now() - timedelta(days=keep_days)).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM depth_articles WHERE created_at < ? AND is_trading_desk = 0",
                (cutoff,),
            )
            deleted = int(cur.rowcount or 0)
            if deleted > 0:
                conn.execute(
                    "DELETE FROM depth_article_vectors WHERE article_id NOT IN (SELECT id FROM depth_articles);"
                )
        return deleted

    # ==================== 纯向量检索引擎 + 原生 SQL 精确代码直查 ====================

    def get_vector_summary(self, model: str) -> dict[str, int]:
        """统计指定 Embedding 模型在深度长文库与快讯库中的向量覆盖进度。"""
        with self._connect() as conn:
            depth_total = conn.execute("SELECT COUNT(*) FROM depth_articles").fetchone()[0]
            depth_embedded = conn.execute(
                "SELECT COUNT(DISTINCT article_id) FROM depth_article_vectors WHERE model = ?",
                (model,),
            ).fetchone()[0]
            depth_chunks = conn.execute(
                "SELECT COUNT(*) FROM depth_article_vectors WHERE model = ?",
                (model,),
            ).fetchone()[0]
            flash_eligible = conn.execute(
                """
                SELECT COUNT(*) FROM news_flashes
                WHERE filter_status != 'RULE_SKIPPED' AND importance != 'NOISE'
                """
            ).fetchone()[0]
            flash_embedded = conn.execute(
                "SELECT COUNT(*) FROM news_flash_vectors WHERE model = ?",
                (model,),
            ).fetchone()[0]
            return {
                "depth_total": int(depth_total),
                "depth_embedded": int(depth_embedded),
                "depth_chunks": int(depth_chunks),
                "flash_eligible": int(flash_eligible),
                "flash_embedded": int(flash_embedded),
            }

    def fetch_unembedded_depth_articles(self, model: str, limit: int = 40) -> list[dict]:
        """按发布时间由近及远捞取尚未生成语义向量的深度研报与长文。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.source_name, d.category, d.author_or_org,
                       d.title, d.content, d.is_trading_desk, d.published_at
                FROM depth_articles d
                WHERE NOT EXISTS (
                    SELECT 1 FROM depth_article_vectors v
                    WHERE v.article_id = d.id AND v.model = ?
                )
                ORDER BY d.published_at DESC, d.id DESC
                LIMIT ?
                """,
                (model, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def fetch_unembedded_flashes(
        self,
        model: str,
        limit: int = 120,
        *,
        include_unscored_new: bool = True,
    ) -> list[dict]:
        """按发布时间由近及远捞取尚未生成原始语义向量的有效财经电报（跳过盘口噪音与重复项）。"""
        status_clause = (
            "f.filter_status != 'RULE_SKIPPED' AND f.importance != 'NOISE'"
            if include_unscored_new
            else "f.filter_status = 'LLM_SCORED' AND f.importance != 'NOISE'"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT f.id, f.source_name, f.title, f.content, f.published_at
                FROM news_flashes f
                WHERE {status_clause}
                  AND NOT EXISTS (
                      SELECT 1 FROM news_flash_vectors v
                      WHERE v.flash_id = f.id AND v.model = ?
                  )
                ORDER BY f.published_at DESC, f.id DESC
                LIMIT ?
                """,
                (model, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def embed_pending_records(
        self,
        embed_client: "EmbeddingClient",
        *,
        depth_limit: int = 40,
        flash_limit: int = 120,
        include_unscored_flashes: bool = True,
    ) -> dict[str, int]:
        """
        将尚未向量化的原始深度长文与原始有效电报批量编码为 BAAI/bge-m3 float16 向量并落盘（零二手标签注入）。
        """
        from core.embedding import build_flash_embed_text, split_depth_article_chunks

        if not embed_client.is_configured():
            return {"embedded_articles": 0, "embedded_chunks": 0, "embedded_flashes": 0}

        model_name = embed_client.model
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        embedded_articles = 0
        embedded_chunks = 0
        embedded_flashes = 0

        if depth_limit > 0:
            pending_depths = self.fetch_unembedded_depth_articles(model_name, limit=depth_limit)
            if pending_depths:
                chunk_meta: list[tuple[int, int, str]] = []
                embed_inputs: list[str] = []
                for art in pending_depths:
                    pairs = split_depth_article_chunks(
                        source_name=art["source_name"],
                        category=art["category"],
                        author_or_org=art["author_or_org"],
                        title=art["title"],
                        content=art["content"],
                        is_trading_desk=bool(art["is_trading_desk"]),
                    )
                    for idx, (raw_chunk, emb_input) in enumerate(pairs):
                        chunk_meta.append((int(art["id"]), idx, raw_chunk))
                        embed_inputs.append(emb_input)

                vectors = embed_client.embed_texts(embed_inputs, batch_size=20)
                with self._connect() as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO depth_article_vectors (
                            article_id, chunk_idx, chunk_text, model, dim, embedding, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (aid, cidx, ctext, model_name, dim, vec_bytes, now_str)
                            for (aid, cidx, ctext), (vec_bytes, dim) in zip(chunk_meta, vectors)
                        ],
                    )
                embedded_articles = len(pending_depths)
                embedded_chunks = len(vectors)

        if flash_limit > 0:
            pending_flashes = self.fetch_unembedded_flashes(
                model_name,
                limit=flash_limit,
                include_unscored_new=include_unscored_flashes,
            )
            if pending_flashes:
                flash_ids = [int(f["id"]) for f in pending_flashes]
                flash_inputs = [
                    build_flash_embed_text(
                        source_name=f["source_name"],
                        title=f["title"],
                        content=f["content"],
                    )
                    for f in pending_flashes
                ]
                f_vectors = embed_client.embed_texts(flash_inputs, batch_size=20)
                self.save_flash_vectors_batch(
                    model_name,
                    [(fid, vec_bytes, dim) for fid, (vec_bytes, dim) in zip(flash_ids, f_vectors)],
                )
                embedded_flashes = len(f_vectors)

        return {
            "embedded_articles": embedded_articles,
            "embedded_chunks": embedded_chunks,
            "embedded_flashes": embedded_flashes,
        }

    def search_depth_articles_vector(
        self,
        query_vec: np.ndarray,
        *,
        model: str,
        limit: int = 5,
        min_score: float = 0.36,
        since_hours: int | None = None,
    ) -> list[dict]:
        """基于 NumPy 分块流式余弦相似度检索一手深度研报与长文原始段落切片。"""
        dim = int(query_vec.shape[0])
        expected_bytes = dim * 2
        best_by_article: dict[int, tuple[float, str]] = {}
        cutoff_clause = ""
        params: list[object] = [model, dim]
        if since_hours is not None:
            cutoff_str = (datetime.now() - timedelta(hours=since_hours)).strftime("%Y-%m-%d %H:%M:%S")
            cutoff_clause = """
                AND article_id IN (SELECT id FROM depth_articles WHERE published_at >= ?)
            """
            params.append(cutoff_str)

        with self._connect() as conn:
            cur = conn.execute(
                f"""
                SELECT article_id, chunk_text, embedding
                FROM depth_article_vectors
                WHERE model = ? AND dim = ?
                {cutoff_clause}
                """,
                params,
            )
            while True:
                rows = cur.fetchmany(4096)
                if not rows:
                    break
                valid = [r for r in rows if len(r["embedding"]) == expected_bytes]
                if not valid:
                    continue
                blob = b"".join(r["embedding"] for r in valid)
                mat = np.frombuffer(blob, dtype=np.float16).reshape(len(valid), dim).astype(np.float32)
                sims = mat @ query_vec
                hit_idxs = np.flatnonzero(sims >= min_score)
                for i in hit_idxs:
                    aid = int(valid[i]["article_id"])
                    sc = float(sims[i])
                    prev = best_by_article.get(aid)
                    if prev is None or sc > prev[0]:
                        best_by_article[aid] = (sc, str(valid[i]["chunk_text"]))

            if not best_by_article:
                return []

            top_pairs = sorted(best_by_article.items(), key=lambda kv: kv[1][0], reverse=True)[: limit * 2]
            top_ids = [aid for aid, _ in top_pairs]
            placeholders = ",".join("?" for _ in top_ids)
            art_map = {
                int(r["id"]): dict(r)
                for r in conn.execute(
                    f"""
                    SELECT id, source_name, category, author_or_org, title,
                           content, url, pdf_url, char_count, is_trading_desk, published_at
                    FROM depth_articles
                    WHERE id IN ({placeholders})
                    """,
                    top_ids,
                ).fetchall()
            }

        raw_hits: list[dict] = []
        for aid, (score, best_chunk) in top_pairs:
            art = art_map.get(aid)
            if art is not None:
                art["sim_score"] = round(score, 4)
                art["matched_chunk"] = best_chunk
                raw_hits.append(art)
        return _dedup_diverse_hits(raw_hits, limit=limit)

    def search_flashes_vector(
        self,
        query_vec: np.ndarray,
        *,
        model: str,
        limit: int = 10,
        min_score: float = 0.36,
        since_hours: int | None = None,
    ) -> list[dict]:
        """基于 NumPy 分块流式余弦相似度检索历史 7×24 一手电报原文。"""
        dim = int(query_vec.shape[0])
        expected_bytes = dim * 2
        scored_ids: list[tuple[int, float]] = []
        cutoff_clause = ""
        params: list[object] = [model, dim]
        if since_hours is not None:
            cutoff_str = (datetime.now() - timedelta(hours=since_hours)).strftime("%Y-%m-%d %H:%M:%S")
            cutoff_clause = """
                AND flash_id IN (SELECT id FROM news_flashes WHERE published_at >= ?)
            """
            params.append(cutoff_str)

        with self._connect() as conn:
            cur = conn.execute(
                f"""
                SELECT flash_id, embedding
                FROM news_flash_vectors
                WHERE model = ? AND dim = ?
                {cutoff_clause}
                """,
                params,
            )
            while True:
                rows = cur.fetchmany(4096)
                if not rows:
                    break
                valid = [r for r in rows if len(r["embedding"]) == expected_bytes]
                if not valid:
                    continue
                blob = b"".join(r["embedding"] for r in valid)
                mat = np.frombuffer(blob, dtype=np.float16).reshape(len(valid), dim).astype(np.float32)
                sims = mat @ query_vec
                hit_idxs = np.flatnonzero(sims >= min_score)
                for i in hit_idxs:
                    scored_ids.append((int(valid[i]["flash_id"]), float(sims[i])))

            if not scored_ids:
                return []

            scored_ids.sort(key=lambda kv: kv[1], reverse=True)
            top_candidates = scored_ids[: limit * 3]
            cand_ids = [fid for fid, _ in top_candidates]
            placeholders = ",".join("?" for _ in cand_ids)
            flash_map = {
                int(r["id"]): dict(r)
                for r in conn.execute(
                    f"""
                    SELECT id, source_name, title, content, url, published_at,
                           importance, sentiment, sectors_json, impact_reason
                    FROM news_flashes
                    WHERE id IN ({placeholders})
                      AND filter_status != 'RULE_SKIPPED'
                      AND importance != 'NOISE'
                    """,
                    cand_ids,
                ).fetchall()
            }

        raw_hits: list[dict] = []
        for fid, score in top_candidates:
            item = flash_map.get(fid)
            if item is not None:
                item["sim_score"] = round(score, 4)
                raw_hits.append(item)
        return _dedup_diverse_hits(raw_hits, limit=limit)

    def _search_exact_sql(
        self,
        terms: list[str],
        *,
        depth_limit: int = 5,
        flash_limit: int = 10,
        since_hours: int | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """
        轻量级原生 SQL `INSTR` 精确匹配（无需 FTS5 虚拟表，万级数据扫描耗时 <5ms）。
        仅用于：1) 查询中包含 6 位股票代码/英文型号（如 301536、HBM3e）时的精确锁定；2) 未配置向量密钥时的极简兜底。
        """
        clean_terms = [t.strip().lower() for t in terms if len(t.strip()) >= 2][:4]
        if not clean_terms:
            return [], []

        cutoff_str = (
            (datetime.now() - timedelta(hours=since_hours)).strftime("%Y-%m-%d %H:%M:%S")
            if since_hours is not None
            else ""
        )

        d_conds = " OR ".join(
            "(INSTR(LOWER(title), ?) > 0 OR INSTR(LOWER(content), ?) > 0 OR INSTR(LOWER(author_or_org), ?) > 0)"
            for _ in clean_terms
        )
        d_params: list[object] = []
        for t in clean_terms:
            d_params.extend([t, t, t])
        if cutoff_str:
            d_conds = f"published_at >= ? AND ({d_conds})"
            d_params.insert(0, cutoff_str)
        d_params.append(depth_limit)

        f_conds = " OR ".join("(INSTR(LOWER(title), ?) > 0 OR INSTR(LOWER(content), ?) > 0)" for _ in clean_terms)
        f_params: list[object] = []
        for t in clean_terms:
            f_params.extend([t, t])
        if cutoff_str:
            f_conds = f"published_at >= ? AND ({f_conds})"
            f_params.insert(0, cutoff_str)
        f_params.append(flash_limit)

        with self._connect() as conn:
            d_rows = (
                conn.execute(
                    f"""
                    SELECT id, source_name, category, author_or_org, title,
                           content, url, pdf_url, char_count, is_trading_desk, published_at
                    FROM depth_articles
                    WHERE {d_conds}
                    ORDER BY published_at DESC
                    LIMIT ?
                    """,
                    d_params,
                ).fetchall()
                if depth_limit > 0
                else []
            )
            f_rows = (
                conn.execute(
                    f"""
                    SELECT id, source_name, title, content, url, published_at,
                           importance, sentiment, sectors_json, impact_reason
                    FROM news_flashes
                    WHERE filter_status != 'RULE_SKIPPED'
                      AND importance != 'NOISE'
                      AND ({f_conds})
                    ORDER BY published_at DESC
                    LIMIT ?
                    """,
                    f_params,
                ).fetchall()
                if flash_limit > 0
                else []
            )
        return [dict(r) for r in d_rows], [dict(r) for r in f_rows]

    def search_knowledge(
        self,
        query: str,
        embed_client: "EmbeddingClient | None",
        *,
        depth_limit: int = 3,
        flash_limit: int = 10,
        min_sim_score: float = 0.36,
        since_hours: int | None = None,
    ) -> dict:
        """
        基于 BAAI/bge-m3 纯语义向量 + 原生 SQL 精确股票代码提权 + 同题多样性去重的统一原文检索引擎。
        """
        code_terms = _EXACT_CODE_OR_TICKER_RE.findall(query or "")

        if embed_client is None or not embed_client.is_configured():
            fallback_terms = _CLEAN_TOKENS_RE.findall(query or "")
            d_sql, f_sql = self._search_exact_sql(
                fallback_terms,
                depth_limit=depth_limit,
                flash_limit=flash_limit,
                since_hours=since_hours,
            )
            return {
                "mode": "sql_fallback",
                "model": "",
                "depths": d_sql,
                "flashes": f_sql,
            }

        vec_stats = self.get_vector_summary(embed_client.model)
        if vec_stats["depth_chunks"] == 0 and vec_stats["flash_embedded"] == 0:
            if vec_stats["depth_total"] > 0 or vec_stats["flash_eligible"] > 0:
                self.embed_pending_records(embed_client, depth_limit=20, flash_limit=60)

        query_vec = embed_client.embed_query(query)
        vec_depths = (
            self.search_depth_articles_vector(
                query_vec,
                model=embed_client.model,
                limit=depth_limit,
                min_score=min_sim_score,
                since_hours=since_hours,
            )
            if depth_limit > 0
            else []
        )
        vec_flashes = (
            self.search_flashes_vector(
                query_vec,
                model=embed_client.model,
                limit=flash_limit,
                min_score=min_sim_score,
                since_hours=since_hours,
            )
            if flash_limit > 0
            else []
        )

        # 若查询包含明确股票代码或英文芯片型号（如 301536、515880、HBM3e），用原生 SQL 精确命中置顶补充
        if code_terms:
            sql_depths, sql_flashes = self._search_exact_sql(
                code_terms,
                depth_limit=depth_limit,
                flash_limit=flash_limit,
                since_hours=since_hours,
            )
            vec_depths = _merge_code_priority(sql_depths, vec_depths, limit=depth_limit)
            vec_flashes = _merge_code_priority(sql_flashes, vec_flashes, limit=flash_limit)

        return {
            "mode": "vector",
            "model": embed_client.model,
            "depths": vec_depths,
            "flashes": vec_flashes,
        }

    # 兼容别名
    search_knowledge_hybrid = search_knowledge


def _merge_code_priority(exact_items: list[dict], vec_items: list[dict], limit: int) -> list[dict]:
    """当查询含明确股票代码/型号时，将精确提及该代码的一手原文置顶并与高分语义向量结果去重合并。"""
    seen_ids: set[int] = set()
    merged: list[dict] = []
    vec_map = {int(x["id"]): x for x in vec_items}
    for item in exact_items:
        rid = int(item["id"])
        # 若该条同时在向量结果中，继承其 sim_score 与 matched_chunk
        rich = vec_map.get(rid, item)
        seen_ids.add(rid)
        merged.append(rich)
        if len(merged) >= limit:
            return merged
    for item in vec_items:
        rid = int(item["id"])
        if rid not in seen_ids:
            seen_ids.add(rid)
            merged.append(item)
            if len(merged) >= limit:
                break
    return merged
