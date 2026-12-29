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
from typing import Iterator

# 匹配常见快讯前缀（如“财联社12月24日电，”、“【标题】”）以便生成更稳定的内容去重指纹
_PREFIX_CLEAN_RE = re.compile(r"^(?:【[^】]{1,60}】\s*)?(?:财联社|同花顺|新浪财经|富途资讯|华尔街见闻)?\d{0,2}月?\d{0,2}日?(?:电|讯)[，,：:\s]*")
_NON_WORD_RE = re.compile(r"\s+")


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
                """
            )
            # 兼容升级已有旧版 news.db：若缺少 is_vip 字段则自动无损补齐列
            try:
                conn.execute("ALTER TABLE news_flashes ADD COLUMN is_vip INTEGER NOT NULL DEFAULT 0;")
            except sqlite3.OperationalError:
                pass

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
                # rowcount == 1 代表该指纹首次出现并成功落库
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
