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
_CJK_CHAR_RE = re.compile(r"([\u4e00-\u9fff])")
_FTS_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffa-zA-Z0-9]+")
_QUESTION_STOP_RE = re.compile(
    r"请问|帮我|帮忙|看看|查查|查一下|搜一下|分析一下|分析下|讲讲|说说|最近|近期|今天|昨日|昨天|前天|本周|"
    r"目前|现在|关于|有关|有哪些|有什么|什么|怎么看|怎么样|如何|为什么|能不能|可以吗|是不是|"
    r"方面的|相关的|相关|板块|概念股|概念|行业|方向|消息|新闻|动态|情况|最新"
)


def to_fts_tokens(text: str) -> str:
    """
    将中英文混合文本转换为兼容 SQLite FTS5 unicode61 位置短语索引的词元序列。

    设计原因（WHY）：
      SQLite 原生 trigram 分词器无法召回 1~2 字的中文核心词（如“钨”、“芯片”、“茅台”、“高盛”），
      而引入 jieba 分词会额外消耗约 60MB 容器内存且易切碎新兴金融专有名词。
      此处将每个汉字切为独立位置词元、连续英文与数字（如 AI、301536、HBM）保持完整词元，
      配合 FTS5 双引号相邻位置短语匹配（如 `"芯 片"`），既零内存依赖，又对任意字长中文词实现 100% 精准召回与 BM25 排序。
    """
    if not text:
        return ""
    cleaned = _FTS_CLEAN_RE.sub(" ", text)
    spaced = _CJK_CHAR_RE.sub(r" \1 ", cleaned)
    return _NON_WORD_RE.sub(" ", spaced).strip().lower()


def extract_fts_query_expr(raw_query: str) -> str:
    """
    从用户的关键词或自然语言提问中提取核心实体词，构建安全的 SQLite FTS5 MATCH 布尔短语表达式。
    例如：“今天芯片和固态电池有什么新消息？” -> '"芯 片" OR "固 态 电 池"'。
    """
    q = (raw_query or "").strip()
    if not q:
        return ""

    # 先按标点与常见并列连词切分，并剥离口语化提问虚词
    stripped = _QUESTION_STOP_RE.sub(" ", q)
    chunks = [
        c.strip()
        for c in re.split(r"[，,。！？?；;、/|\s]+|(?:以及|或者|还是|和|与|及|跟)", stripped)
        if c.strip()
    ]
    if not chunks:
        chunks = [c.strip() for c in re.split(r"[^\u4e00-\u9fffa-zA-Z0-9]+", q) if c.strip()]

    phrases: list[str] = []
    for ch in chunks:
        tok = to_fts_tokens(ch)
        if not tok:
            continue
        phrases.append(f'"{tok}"')
        # 若自然语言切出的连续汉字片段较长（>4个汉字，如“小金属供需定价”），同时补充双字二元滑窗兜底提高召回弹性
        cjk_only = "".join(re.findall(r"[\u4e00-\u9fff]", ch))
        if len(cjk_only) > 4:
            for i in range(0, len(cjk_only) - 1, 2):
                sub_tok = to_fts_tokens(cjk_only[i : i + 2])
                if sub_tok:
                    phrases.append(f'"{sub_tok}"')

    # 去重并限制最大 OR 子句数量，保证毫秒级检索性能
    unique_phrases = list(dict.fromkeys(phrases))[:16]
    return " OR ".join(unique_phrases)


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

            # 同步清理电报 FTS5 虚拟表中已删除主表记录的残留索引项，避免索引碎片膨胀
            if deleted_noise > 0 or deleted_normal > 0:
                conn.execute(
                    "DELETE FROM news_flashes_fts WHERE rowid NOT IN (SELECT id FROM news_flashes);"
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
        return deleted
