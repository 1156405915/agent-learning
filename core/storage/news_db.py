"""
SQLite 统一财经快讯仓储模块（WAL 并发读写模式）。
职责：
  1. 为 7×24 快讯采集 Agent 提供零运维、低内存占用的持久化入库与唯一指纹去重；
  2. 沉淀大模型结构化投研标签（重要等级、多空情绪、受影响 A 股板块、传导逻辑）；
  3. 作为共享数据底座，供后续「每日早晚报 Agent」与「行业深度分析 Agent」直接按时间或板块检索。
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

# 匹配常见快讯前缀（如“财联社12月24日电，”、“【标题】”）以便生成更稳定的内容去重指纹
_PREFIX_CLEAN_RE = re.compile(r"^(?:【[^】]{1,60}】\s*)?(?:财联社|同花顺|新浪财经|富途资讯|华尔街见闻)?\d{0,2}月?\d{0,2}日?(?:电|讯)[，,：:\s]*")
_NON_WORD_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"([\u4e00-\u9fff])")
_FTS_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffa-zA-Z0-9]+")
_EXACT_CODE_OR_TICKER_RE = re.compile(r"[a-zA-Z0-9]{2,}")


def to_fts_tokens(text: str) -> str:
    """
    将中英文混合文本转换为兼容 SQLite FTS5 unicode61 位置短语索引的词元序列。
    作为 AI 向量语义检索的精确代码/专有名词辅助通道（Hybrid RRF 融合）与无向量密钥时的降级兜底。
    """
    if not text:
        return ""
    cleaned = _FTS_CLEAN_RE.sub(" ", text)
    spaced = _CJK_CHAR_RE.sub(r" \1 ", cleaned)
    return _NON_WORD_RE.sub(" ", spaced).strip().lower()


def extract_fts_query_expr(raw_query: str) -> str:
    """
    按自然标点与空白提取纯字面精确短语表达式（不做任何硬编码同义词或人工停用词替换，语义理解全权交由 AI 向量模型负责）。
    主要用于精确锁定股票代码（如 `301536`）、英文型号（如 `HBM3e`）或专有栏目名（如 `追风交易台`）。
    """
    q = (raw_query or "").strip()
    if not q:
        return ""
    parts = [p.strip() for p in _FTS_CLEAN_RE.split(q) if p.strip()]
    phrases: list[str] = []
    for part in parts[:10]:
        tok = to_fts_tokens(part)
        if tok:
            phrases.append(f'"{tok}"')
    return " OR ".join(dict.fromkeys(phrases))


@dataclass(frozen=True)
class DepthArticleItem:
    """标准化后的单篇深度投研长文/券商研报传输对象。"""

    source: str               # 源短标识：em_report / yicai / wscn_depth
    source_name: str          # 源中文名：东财行业研报 / 第一财经深度 / 华尔街见闻深度
    category: str             # 行业或频道分类（如 化学制药 / 小金属 / 科技 / 宏观）
    author_or_org: str        # 券商研究所或作者名称（如 山西证券 / 中邮证券 / 追风交易台）
    title: str                # 文章或研报完整标题
    content: str              # 清洗后的完整长文正文
    url: str                  # 官方网页原文唯一链接（去重主键）
    pdf_url: str              # 券商原版 PDF 下载链接（非研报为空字符串）
    published_at: str         # 发布时间（YYYY-MM-DD HH:MM:SS）
    is_trading_desk: bool = False  # 是否命中《追风交易台》或高盛/大摩/瑞银等外资大行研报拆解


@dataclass(frozen=True)
class FlashNewsItem:
    """标准化后的单条 7×24 财经快讯传输对象。"""

    source: str          # 源短标识：cls / wscn / ths / futu
    source_name: str     # 源中文名：财联社电报 / 华尔街见闻 / 同花顺快讯 / 富途全球快讯
    title: str           # 快讯标题（无标题源自动提取首句）
    content: str         # 快讯完整正文
    url: str             # 原文链接（全源补齐可点击详情页 URL）
    published_at: str    # 发布时间（YYYY-MM-DD HH:MM:SS）
    is_vip: bool = False # 是否为源平台官方标红重点快讯（如财联社 A/B 级、华尔街见闻 score>=2）


def build_dedup_hash(source: str, title: str, content: str) -> str:
    """
    对快讯正文去除报头套话与空白后计算 SHA1 唯一指纹。
    业务目的：避免同一平台在列表滚动刷新时因微小换行差异导致同一条电报被重复入库。
    """
    core_text = content.strip() or title.strip()
    core_text = _PREFIX_CLEAN_RE.sub("", core_text)
    core_text = _NON_WORD_RE.sub("", core_text)
    # 截取前 240 个核心字符计算哈希，兼顾长文稳定性与短电报区分度
    raw_key = f"{source}:{core_text[:240]}"
    return hashlib.sha1(raw_key.encode("utf-8")).hexdigest()


class NewsRepository:
    """
    基于 SQLite3 (WAL 模式) 的快讯数据仓储类。
    单文件落盘、零独立进程开销，完美支持多定时任务并发读写。
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """建立带 WAL 模式与行字典工厂的数据库连接上下文，自动提交或回滚事务。"""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        # 开启 WAL 日志模式避免读写互斥锁冲突，busy_timeout 防止极端并发下立即抛错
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
        """初始化快讯表、个人持仓表及查询索引，可重复执行。"""
        with self._connect() as conn:
            conn.executescript(
                """
                -- 财经快讯：保留采集原文、筛选结果和飞书推送记录。
                CREATE TABLE IF NOT EXISTS news_flashes (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,  -- 本地快讯编号，用于回写评级和推送结果
                    dedup_hash      TEXT NOT NULL UNIQUE,              -- 来源与清洗后文本生成的指纹，用于同源去重
                    source          TEXT NOT NULL,                     -- 来源标识，如 cls、ths、futu
                    source_name     TEXT NOT NULL,                     -- 展示用来源名称，如财联社电报
                    title           TEXT NOT NULL,                     -- 快讯标题，来源无标题时取正文首句
                    content         TEXT NOT NULL,                     -- 快讯正文
                    url             TEXT NOT NULL DEFAULT '',          -- 原文链接，未提供时留空
                    published_at    TEXT NOT NULL,                     -- 来源发布时间，用于按新闻发生先后排序
                    filter_status   TEXT NOT NULL DEFAULT 'NEW',       -- NEW 待处理，RULE_SKIPPED 规则跳过，LLM_SCORED 已评级
                    skip_reason     TEXT NOT NULL DEFAULT '',          -- 跳过评级的原因，如跨来源重复
                    importance      TEXT NOT NULL DEFAULT '',          -- 重要等级：S、A、B 或 NOISE（噪音），未评级时留空
                    sentiment       TEXT NOT NULL DEFAULT '',          -- 市场影响：BULL 利多，BEAR 利空，NEUTRAL 中性
                    sectors_json    TEXT NOT NULL DEFAULT '[]',        -- 受影响的 A 股板块名称列表，按 JSON 数组保存
                    impact_reason   TEXT NOT NULL DEFAULT '',          -- 模型对事件影响及传导逻辑的说明
                    is_pushed       INTEGER NOT NULL DEFAULT 0,         -- 0 未推送，1 已成功推送至飞书
                    pushed_at       TEXT NOT NULL DEFAULT '',          -- 飞书推送成功时间，未推送时留空
                    is_vip          INTEGER NOT NULL DEFAULT 0,         -- 0 普通快讯，1 源平台官方标红加粗重点快讯
                    created_at      TEXT NOT NULL                      -- 本地入库时间，用于近期检索和过期清理
                );

                -- 按入库时间查找近期快讯和待清理记录。
                CREATE INDEX IF NOT EXISTS idx_news_flashes_created_at
                    ON news_flashes(created_at);
                -- 按处理状态查找尚未完成筛选的快讯。
                CREATE INDEX IF NOT EXISTS idx_news_flashes_status
                    ON news_flashes(filter_status);
                -- 按推送状态和入库时间筛选记录，清理时保留已推送快讯。
                CREATE INDEX IF NOT EXISTS idx_news_flashes_pushed
                    ON news_flashes(is_pushed, created_at);
                -- 按重要等级筛选快讯，并按来源发布时间检索。
                CREATE INDEX IF NOT EXISTS idx_news_flashes_importance
                    ON news_flashes(importance, published_at);

                -- 个人持仓：每个证券代码只保留一条当前持仓，不记录交易流水。
                CREATE TABLE IF NOT EXISTS portfolio_holdings (
                    code         TEXT PRIMARY KEY,               -- 证券代码，按文本保存以保留前导零
                    name         TEXT NOT NULL DEFAULT '',       -- 股票或 ETF 名称
                    shares       INTEGER NOT NULL DEFAULT 1000,  -- 持仓数量，股票按股、ETF 按份计
                    cost_price   REAL NOT NULL DEFAULT 0.0,      -- 单位持仓成本（元），0 表示未填写，不计算盈亏
                    updated_at   TEXT NOT NULL                   -- 最近一次录入或更新持仓的时间
                );

                -- 深度投研长文库：存储东财券商行业研报、第一财经产业长文与华尔街见闻深度文章完整正文。
                CREATE TABLE IF NOT EXISTS depth_articles (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    url             TEXT NOT NULL UNIQUE,        -- 原文唯一链接，用于每小时增量同步防重
                    source          TEXT NOT NULL,               -- 来源标识：em_report / yicai / wscn_depth
                    source_name     TEXT NOT NULL,               -- 来源中文名
                    category        TEXT NOT NULL DEFAULT '',    -- 细分行业或栏目分类
                    author_or_org   TEXT NOT NULL DEFAULT '',    -- 券商研究所或作者
                    title           TEXT NOT NULL,               -- 完整标题
                    content         TEXT NOT NULL,               -- 完整纯文本正文
                    pdf_url         TEXT NOT NULL DEFAULT '',    -- 券商研报官方 PDF 原件地址
                    char_count      INTEGER NOT NULL DEFAULT 0,  -- 正文字数统计
                    is_trading_desk INTEGER NOT NULL DEFAULT 0,  -- 1 代表命中《追风交易台》或高盛/大摩等外资投行研报精解
                    published_at    TEXT NOT NULL,               -- 文章发布时间
                    created_at      TEXT NOT NULL                -- 本地同步入库时间
                );

                CREATE INDEX IF NOT EXISTS idx_depth_articles_pub
                    ON depth_articles(published_at DESC);
                CREATE INDEX IF NOT EXISTS idx_depth_articles_source
                    ON depth_articles(source, published_at DESC);
                CREATE INDEX IF NOT EXISTS idx_depth_articles_desk
                    ON depth_articles(is_trading_desk, published_at DESC);

                -- 电报快讯 FTS5 全文检索虚拟表（rowid 与 news_flashes.id 一一对应）
                CREATE VIRTUAL TABLE IF NOT EXISTS news_flashes_fts USING fts5(
                    title_seg,
                    sectors_seg,
                    content_seg
                );

                -- 深度长文 FTS5 全文检索虚拟表（rowid 与 depth_articles.id 一一对应）
                CREATE VIRTUAL TABLE IF NOT EXISTS depth_articles_fts USING fts5(
                    title_seg,
                    meta_seg,
                    content_seg
                );

                -- 深度长文 AI 语义向量切片表（单篇长文切成最多 6 段 float16 归一化向量，供 NumPy 毫秒级余弦检索）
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

                -- 7×24 高价值财经电报 AI 语义向量表（过滤盘口噪音后按单条电报存储 float16 归一化向量）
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
                """
            )
            # 兼容升级已有旧版 news.db：若缺少 is_vip 字段则自动无损补齐列
            try:
                conn.execute("ALTER TABLE news_flashes ADD COLUMN is_vip INTEGER NOT NULL DEFAULT 0;")
            except sqlite3.OperationalError:
                pass

            # 自动回填升级前已存在的历史快讯进 FTS5 索引（幂等差集补齐，3500 条仅需约 0.2 秒）
            missing_flashes = conn.execute(
                """
                SELECT id, title, content, sectors_json, impact_reason
                FROM news_flashes
                WHERE id NOT IN (SELECT rowid FROM news_flashes_fts)
                """
            ).fetchall()
            if missing_flashes:
                conn.executemany(
                    "INSERT INTO news_flashes_fts(rowid, title_seg, sectors_seg, content_seg) VALUES (?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]),
                            to_fts_tokens(r["title"]),
                            to_fts_tokens(f"{r['sectors_json']} {r['impact_reason']}"),
                            to_fts_tokens(r["content"]),
                        )
                        for r in missing_flashes
                    ],
                )

    def insert_new_flashes(self, items: list[FlashNewsItem]) -> list[dict]:
        """
        批量幂等写入采集到的快讯，仅返回本轮真正新增入库的记录列表（携带自增主键 id）。
        已存在于数据库中的历史快讯会被 UNIQUE 约束静默忽略，不会重复进入后续过滤与大模型环节。
        """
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
                # rowcount == 1 代表该指纹首次出现并成功落库，同步写入电报 FTS5 全文索引
                if cur.rowcount == 1 and cur.lastrowid is not None:
                    new_id = int(cur.lastrowid)
                    conn.execute(
                        "INSERT INTO news_flashes_fts(rowid, title_seg, sectors_seg, content_seg) VALUES (?, ?, '', ?)",
                        (new_id, to_fts_tokens(item.title), to_fts_tokens(item.content)),
                    )
                    newly_inserted.append({
                        "id": new_id,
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

    def fetch_pending_new_flashes(self, limit: int = 50) -> list[dict]:
        """
        查询库中状态仍为 NEW 的待处理快讯（例如上次用了 --collect-only 仅入库、或网络闪断未完成评级的记录）。
        """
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

    def mark_rule_skipped(self, item_id: int, reason: str) -> None:
        """将未通过本地规则初筛或命中跨源重复的快讯标记为 RULE_SKIPPED，保留原文备查但不再送审 LLM。"""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE news_flashes
                SET filter_status = 'RULE_SKIPPED', skip_reason = ?
                WHERE id = ?
                """,
                (reason[:120], item_id),
            )

    def save_llm_evaluation(
        self,
        item_id: int,
        *,
        importance: str,
        sentiment: str,
        sectors: list[str],
        impact_reason: str,
    ) -> None:
        """回写大模型对快讯的投研定级、多空情绪、受影响板块与传导逻辑。"""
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
                    importance.upper().strip(),
                    sentiment.upper().strip(),
                    sectors_str,
                    impact_reason.strip(),
                    item_id,
                ),
            )
            # 同步将大模型推演出的映射板块与传导逻辑补入电报 FTS5 索引，使按板块名检索也能精准命中
            row = conn.execute(
                "SELECT title, content FROM news_flashes WHERE id = ?",
                (item_id,),
            ).fetchone()
            if row is not None:
                conn.execute("DELETE FROM news_flashes_fts WHERE rowid = ?", (item_id,))
                conn.execute(
                    "INSERT INTO news_flashes_fts(rowid, title_seg, sectors_seg, content_seg) VALUES (?, ?, ?, ?)",
                    (
                        item_id,
                        to_fts_tokens(row["title"]),
                        to_fts_tokens(f"{' '.join(sectors)} {impact_reason}"),
                        to_fts_tokens(row["content"]),
                    ),
                )

    def mark_pushed(self, item_id: int) -> None:
        """记录该条重磅快讯已成功推送飞书，作为后续跨平台近似防重与审计的依据。"""
        pushed_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE news_flashes
                SET is_pushed = 1, pushed_at = ?
                WHERE id = ?
                """,
                (pushed_ts, item_id),
            )

    def get_recent_pushed_or_high_texts(self, hours: int = 4) -> list[str]:
        """
        读取最近 N 小时内【已推送】或【已被评为 S/A 级】的快讯文本，
        用于拦截“财联社刚发完、2分钟后同花顺改几个字跟发同一事件”的跨平台重复推送。
        """
        cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT title, content
                FROM news_flashes
                WHERE created_at >= ?
                  AND (is_pushed = 1 OR importance IN ('S', 'A'))
                ORDER BY id DESC
                LIMIT 100
                """,
                (cutoff,),
            ).fetchall()
            return [f"{r['title']} {r['content']}" for r in rows]

    def get_recent_high_value_flashes(
        self,
        hours: int = 24,
        levels: tuple[str, ...] = ("S", "A", "B"),
    ) -> list[dict]:
        """
        按时间范围与等级检索近期高价值快讯（供早晚报汇总或行业热点复盘直接调用）。
        """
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
        """统计当前新闻库总条数、已评级数与已推送数，方便日志监控入库健康度。"""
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
        """
        按投研价值分级自动清理过期历史数据，将 40G 小硬盘服务器上的数据库体积永久封顶在百兆以内：
          1. 盘口流水账与噪音（RULE_SKIPPED / NOISE）：仅保留最近 noise_keep_days（默认 30 天）；
          2. 普通一般资讯（B 级）：保留最近 normal_keep_days（默认 365 天）；
          3. S 级 / A 级重磅催化及所有曾推送飞书（is_pushed=1）的精华记录：永久保留，绝不清理。
        删除释放的数据页会被 SQLite 自动复用于后续新快讯写入，并同步执行 WAL 截断检查点回收日志空间。
        """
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

            # 同步清理电报 FTS5 虚拟表与语义向量表中已删除主表记录的残留项，避免索引碎片膨胀
            if deleted_noise > 0 or deleted_normal > 0:
                conn.execute(
                    "DELETE FROM news_flashes_fts WHERE rowid NOT IN (SELECT id FROM news_flashes);"
                )
                conn.execute(
                    "DELETE FROM news_flash_vectors WHERE flash_id NOT IN (SELECT id FROM news_flashes);"
                )

        # 若发生了批量清理或日常凌晨维护，主动触发 TRUNCATE 检查点将 .db-wal 日志归零回收磁盘
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

        return {
            "deleted_noise": deleted_noise,
            "deleted_normal": deleted_normal,
        }

    # ==================== 个人持仓管理（供飞书机器人双向指令读写） ====================

    def upsert_holding(self, code: str, name: str, shares: int, cost_price: float) -> None:
        """新增或更新单只持仓股的股数与成本价，供飞书指令随时维护个人持仓。"""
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
        """从持仓表中移除指定股票代码，返回是否实际删除了记录。"""
        clean_code = code.strip().zfill(6)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM portfolio_holdings WHERE code = ?", (clean_code,))
            return (cur.rowcount or 0) > 0

    def list_holdings(self) -> list[dict]:
        """按更新时间倒序读取当前记录的全部持仓股票。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT code, name, shares, cost_price, updated_at
                FROM portfolio_holdings
                ORDER BY updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_news_context(self, limit: int = 20) -> list[dict]:
        """提取库中最新入库的高价值或待评财经快讯，作为飞书自由问答的实时市场背景上下文。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_name, title, content, published_at, importance, sectors_json, impact_reason
                FROM news_flashes
                WHERE filter_status != 'RULE_SKIPPED'
                  AND importance != 'NOISE'
                ORDER BY published_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ==================== 深度投研长文入库与双库 FTS5 全文检索 ====================

    def filter_unseen_depth_urls(self, candidate_urls: list[str]) -> set[str]:
        """
        批量比对候选文章 URL，仅返回尚未存在于 depth_articles 表中的全新 URL 集合。
        业务目的：每小时增量同步时跳过已入库文章的详情页抓取请求，提速 5 倍以上并降低源站负载。
        """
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
        """
        批量幂等写入深度长文/券商研报，并原子级同步建立 depth_articles_fts 全文检索索引。
        返回本轮实际新增入库的摘要列表。
        """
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
                    new_id = int(cur.lastrowid)
                    meta_txt = f"{item.source_name} {item.category} {item.author_or_org}"
                    if item.is_trading_desk:
                        meta_txt += " 追风交易台 外资投行研报"
                    conn.execute(
                        "INSERT INTO depth_articles_fts(rowid, title_seg, meta_seg, content_seg) VALUES (?, ?, ?, ?)",
                        (
                            new_id,
                            to_fts_tokens(clean_title),
                            to_fts_tokens(meta_txt),
                            to_fts_tokens(clean_content),
                        ),
                    )
                    inserted.append({
                        "id": new_id,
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
        """统计深度长文库总篇数、追风交易台/外资研报精品篇数及各源分布。"""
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

    def search_depth_articles_fts(self, query: str, limit: int = 5) -> list[dict]:
        """
        使用 SQLite FTS5 + BM25 权重（标题×8、行业机构标签×3、正文×1）毫秒级检索最相关的深度研报与长文。
        """
        match_expr = extract_fts_query_expr(query)
        if not match_expr:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.source_name, d.category, d.author_or_org, d.title,
                       d.content, d.url, d.pdf_url, d.char_count, d.is_trading_desk,
                       d.published_at,
                       bm25(depth_articles_fts, 8.0, 3.0, 1.0) AS rank_score
                FROM depth_articles_fts
                JOIN depth_articles d ON d.id = depth_articles_fts.rowid
                WHERE depth_articles_fts MATCH ?
                ORDER BY rank_score ASC, d.published_at DESC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def search_flashes_fts(self, query: str, limit: int = 10) -> list[dict]:
        """
        使用 SQLite FTS5 + BM25 权重（标题×6、大模型映射板块×5、正文×1）毫秒级检索历史 7×24 电报快讯。
        自动过滤已被判定为纯盘口噪音（NOISE）的无价值记录。
        """
        match_expr = extract_fts_query_expr(query)
        if not match_expr:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.id, f.source_name, f.title, f.content, f.url, f.published_at,
                       f.importance, f.sentiment, f.sectors_json, f.impact_reason,
                       bm25(news_flashes_fts, 6.0, 5.0, 1.0) AS rank_score
                FROM news_flashes_fts
                JOIN news_flashes f ON f.id = news_flashes_fts.rowid
                WHERE news_flashes_fts MATCH ?
                  AND f.importance != 'NOISE'
                ORDER BY rank_score ASC, f.published_at DESC
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def cleanup_expired_depth_articles(self, keep_days: int = 540) -> int:
        """
        清理超过 keep_days（默认 540 天即一年半）的普通深度长文并同步维护 FTS5 索引，
        命中《追风交易台》或外资大行研报的精品长文（is_trading_desk=1）永久保留。
        """
        cutoff = (datetime.now() - timedelta(days=keep_days)).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM depth_articles
                WHERE created_at < ?
                  AND is_trading_desk = 0
                """,
                (cutoff,),
            )
            deleted = int(cur.rowcount or 0)
            if deleted > 0:
                conn.execute(
                    "DELETE FROM depth_articles_fts WHERE rowid NOT IN (SELECT id FROM depth_articles);"
                )
                conn.execute(
                    "DELETE FROM depth_article_vectors WHERE article_id NOT IN (SELECT id FROM depth_articles);"
                )
        return deleted

    # ==================== AI 语义向量（BAAI/bge-m3）入库与混合检索（Hybrid RAG） ====================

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
        """按发布时间由近及远捞取尚未生成指定模型语义向量的深度研报与长文。"""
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
        include_unscored_new: bool = False,
    ) -> list[dict]:
        """
        按发布时间由近及远捞取尚未向量化的高价值财经电报（自动跳过盘口流水账噪音 RULE_SKIPPED / NOISE）。
        默认优先向量化已完成大模型板块推演（LLM_SCORED）的电报，使向量同时蕴含隐性产业链标签。
        """
        status_clause = (
            "f.filter_status != 'RULE_SKIPPED' AND f.importance != 'NOISE'"
            if include_unscored_new
            else "f.filter_status = 'LLM_SCORED' AND f.importance != 'NOISE'"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT f.id, f.source_name, f.title, f.content,
                       f.sectors_json, f.impact_reason, f.published_at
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
        include_unscored_flashes: bool = False,
    ) -> dict[str, int]:
        """
        增量将尚未向量化的深度长文与高价值快讯批量编码为 BAAI/bge-m3 float16 语义向量并写入 SQLite。
        供 `depth_sync`、`telegraph_monitor` 增量钩子及 `scripts/backfill_embeddings.py` 复用。
        """
        from core.embedding import build_flash_embed_text, split_depth_article_chunks

        if not embed_client.is_configured():
            return {"embedded_articles": 0, "embedded_chunks": 0, "embedded_flashes": 0}

        model_name = embed_client.model
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        embedded_articles = 0
        embedded_chunks = 0
        embedded_flashes = 0

        # 1. 批量切片并向量化深度长文/券商研报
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

        # 2. 批量向量化高价值 7×24 财经电报
        if flash_limit > 0:
            pending_flashes = self.fetch_unembedded_flashes(
                model_name,
                limit=flash_limit,
                include_unscored_new=include_unscored_flashes,
            )
            if pending_flashes:
                flash_ids: list[int] = []
                flash_inputs: list[str] = []
                for f in pending_flashes:
                    try:
                        secs = " ".join(json.loads(f.get("sectors_json") or "[]"))
                    except json.JSONDecodeError:
                        secs = str(f.get("sectors_json") or "")
                    flash_ids.append(int(f["id"]))
                    flash_inputs.append(
                        build_flash_embed_text(
                            source_name=f["source_name"],
                            title=f["title"],
                            content=f["content"],
                            sectors_text=secs,
                            impact_reason=f.get("impact_reason") or "",
                        )
                    )

                f_vectors = embed_client.embed_texts(flash_inputs, batch_size=20)
                with self._connect() as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO news_flash_vectors (
                            flash_id, model, dim, embedding, created_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        [
                            (fid, model_name, dim, vec_bytes, now_str)
                            for fid, (vec_bytes, dim) in zip(flash_ids, f_vectors)
                        ],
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
    ) -> list[dict]:
        """
        基于 NumPy 分块流式矩阵内积（峰值内存 < 25MB，支持十万级切片毫秒检索）计算深度长文余弦相似度。
        自动聚合单篇文章得分最高的核心证据切片（`matched_chunk`），直接定位长研报中最契合提问的段落。
        """
        dim = int(query_vec.shape[0])
        expected_bytes = dim * 2
        best_by_article: dict[int, tuple[float, str]] = {}

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT article_id, chunk_text, embedding
                FROM depth_article_vectors
                WHERE model = ? AND dim = ?
                """,
                (model, dim),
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

            top_pairs = sorted(best_by_article.items(), key=lambda kv: kv[1][0], reverse=True)[:limit]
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

        results: list[dict] = []
        for aid, (score, best_chunk) in top_pairs:
            art = art_map.get(aid)
            if art is not None:
                art["sim_score"] = round(score, 4)
                art["matched_chunk"] = best_chunk
                results.append(art)
        return results

    def search_flashes_vector(
        self,
        query_vec: np.ndarray,
        *,
        model: str,
        limit: int = 10,
        min_score: float = 0.36,
    ) -> list[dict]:
        """基于 NumPy 分块流式余弦相似度检索历史 7×24 高价值财经电报。"""
        dim = int(query_vec.shape[0])
        expected_bytes = dim * 2
        scored_ids: list[tuple[int, float]] = []

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT flash_id, embedding
                FROM news_flash_vectors
                WHERE model = ? AND dim = ?
                """,
                (model, dim),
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
            top_candidates = scored_ids[: limit * 2]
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

        results: list[dict] = []
        for fid, score in top_candidates:
            item = flash_map.get(fid)
            if item is not None:
                item["sim_score"] = round(score, 4)
                results.append(item)
                if len(results) >= limit:
                    break
        return results

    def search_knowledge_hybrid(
        self,
        query: str,
        embed_client: "EmbeddingClient | None",
        *,
        depth_limit: int = 3,
        flash_limit: int = 10,
        min_sim_score: float = 0.36,
    ) -> dict:
        """
        AI 语义向量为主（BAAI/bge-m3）+ FTS5 精确股票代码/型号为辅的混合检索引擎（Weighted RRF 融合）。

        工作机制：
          1. 只要配置了 `EMBEDDING_API_KEY`，直接用向量模型理解用户任意自然语言提问（如“版块 消费呢”、“大家不敢花钱利好谁”）；
          2. 若首次提问时向量表尚为空，自动热启动编码最新 20 篇深度研报 + 60 条高优电报（约 1~2 秒），保证开箱即用；
          3. 同时用轻量 FTS5 辅助锁定 6 位股票代码（如 `301536`）或英文芯片型号（如 `HBM3e`），经加权 RRF 融合排序；
          4. 若未配置向量密钥或接口异常，平滑降级至 FTS5 并如实返回检索模式标识。
        """
        fts_depths = self.search_depth_articles_fts(query, limit=max(depth_limit * 2, 6))
        fts_flashes = self.search_flashes_fts(query, limit=max(flash_limit * 2, 12))

        if embed_client is None or not embed_client.is_configured():
            return {
                "mode": "fts5_only",
                "model": "",
                "depths": fts_depths[:depth_limit],
                "flashes": fts_flashes[:flash_limit],
            }

        # 首次启用且向量表为空时，自动热启动编码近期核心数据，避免冷启动 0 向量命中
        vec_stats = self.get_vector_summary(embed_client.model)
        if vec_stats["depth_chunks"] == 0 and vec_stats["flash_embedded"] == 0:
            if vec_stats["depth_total"] > 0 or vec_stats["flash_eligible"] > 0:
                self.embed_pending_records(
                    embed_client,
                    depth_limit=20,
                    flash_limit=60,
                    include_unscored_flashes=True,
                )

        query_vec = embed_client.embed_query(query)
        vec_depths = self.search_depth_articles_vector(
            query_vec,
            model=embed_client.model,
            limit=max(depth_limit * 3, 10),
            min_score=min_sim_score,
        )
        vec_flashes = self.search_flashes_vector(
            query_vec,
            model=embed_client.model,
            limit=max(flash_limit * 2, 16),
            min_score=min_sim_score,
        )

        # 仅当用户提问中明确包含股票代码/英文数字型号时，才允许未被向量召回的纯 FTS 精确命中参与补充，彻底杜绝中文口语字面噪音干扰
        has_exact_code = bool(_EXACT_CODE_OR_TICKER_RE.search(query))

        merged_depths = _rrf_merge_records(
            vec_items=vec_depths,
            fts_items=fts_depths,
            limit=depth_limit,
            allow_fts_only=has_exact_code,
        )
        merged_flashes = _rrf_merge_records(
            vec_items=vec_flashes,
            fts_items=fts_flashes,
            limit=flash_limit,
            allow_fts_only=has_exact_code,
        )

        return {
            "mode": "vector_hybrid",
            "model": embed_client.model,
            "depths": merged_depths,
            "flashes": merged_flashes,
        }


def _rrf_merge_records(
    *,
    vec_items: list[dict],
    fts_items: list[dict],
    limit: int,
    allow_fts_only: bool,
    rrf_k: int = 60,
) -> list[dict]:
    """
    使用加权倒数排名融合（Weighted Reciprocal Rank Fusion）合并 AI 向量召回列表与精确字面召回列表。
    AI 语义向量权重为 1.0（主干），FTS5 精确命中权重为 0.45（为同时命中代码/专有名词的高相关结果加分置顶）。
    """
    by_id: dict[int, dict] = {}
    scores: dict[int, float] = {}

    for rank, item in enumerate(vec_items):
        rid = int(item["id"])
        by_id[rid] = item
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank + 1)

    for rank, item in enumerate(fts_items):
        rid = int(item["id"])
        if rid in by_id:
            # 已被 AI 语义向量召回，同时又有精确词命中：予以双重确认加权提权
            scores[rid] += 0.45 / (rrf_k + rank + 1)
        elif allow_fts_only:
            # 查询含明确代码/英文型号（如 301536、HBM3e），保留精确命中兜底
            by_id[rid] = item
            scores[rid] = scores.get(rid, 0.0) + 0.45 / (rrf_k + rank + 1)

    ranked_ids = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)[:limit]
    return [by_id[i] for i in ranked_ids]
