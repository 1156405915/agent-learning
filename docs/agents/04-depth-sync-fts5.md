# 04 - 三源深度长文每小时同步与双库 FTS5 全文搜索引擎 (`depth_sync`)

## 1. 设计背景与“快慢双库”协同架构

7×24 短快讯（`telegraph_monitor`）解决的是**“第一时间感知突发事件”**，但缺少深度产业测算数据与研报逻辑。为此本模块新增 `depth_sync` Agent，每整点 1 小时（`0 * * * *`）**全程 `0 Token`** 增量同步三大无重复原创深度信源，并与电报快讯表共同构建 **双表 `SQLite FTS5` 全文检索引擎**：

1. **东方财富 · 持牌券商行业深度研报 (`em_report`)**：提取完整投资要点正文并附带官方原版 PDF 报告直达链接；
2. **第一财经 · 一线记者产业深度长文 (`yicai`)**：过滤短快讯，仅收录 700 字以上的独家产业调查特稿；
3. **华尔街见闻 · 免费宏观与科技深度 (`wscn_depth`)**：自动跳过 VIP 锁文，并识别高亮 **《追风交易台》及高盛/大摩/瑞银等外资大行研报拆解**（`is_trading_desk=1`）。

---

## 2. 核心技术难点突破：零内存开销的中文 FTS5 位置短语索引

### 为什么不能直接用 SQLite 默认分词器或 `trigram`？
* **默认 `unicode61` 分词器**：按空格分词，遇到无空格的连续中文句子会将整句话当成一个词，导致中文搜索完全失效；
* **`trigram` 三元组分词器**：最低只能索引 `≥ 3` 个字符的字符串——实测搜 **`"钨"`、`"芯片"`、`"茅台"`、`"高盛"`** 等 1~2 字核心金融词会返回 **`0` 条结果**；
* **外挂 `jieba` 分词**：需常驻加载数十 MB 词典占用容器内存，且容易将新兴金融专有名词（如 `GEO`、`HBM`）切碎。

### 我们的解决方案：汉字单字位置词元 + FTS5 相邻短语匹配 (`core/storage/news_db.py`)
* **入库索引时**：通过 `to_fts_tokens()` 将每个汉字切为独立位置词元，连续英文与数字（`AI`、`301536`、`HBM`）保持完整词元；
* **检索打分时**：通过 `extract_fts_query_expr()` 自动剥离自然语言提问虚词，生成 `FTS5` 双引号相邻位置短语查询（如 `'"芯 片" OR "固 态 电 池"'`），同时对 `news_flashes_fts`（电报库）与 `depth_articles_fts`（长文库）执行 **`BM25` 标题加权相关性排序**：
  * `depth_articles_fts`：`bm25(..., 8.0, 3.0, 1.0)`（标题权重 ×8、机构行业标签 ×3、正文 ×1）
  * `news_flashes_fts`：`bm25(..., 6.0, 5.0, 1.0)`（标题权重 ×6、大模型推演板块 ×5、正文 ×1）

```mermaid
flowchart LR
    subgraph 每小时增量囤粮 ["每小时 0 Token 增量同步 (depth_sync)"]
        S1["东财行业研报"] & S2["第一财经长文"] & S3["华尔街见闻深度"] --> URLDiff["URL 唯一索引差集比对<br/>(已入库文章跳过详情请求)"]
        URLDiff --> DB[("SQLite: depth_articles<br/>+ depth_articles_fts")]
    end

    subgraph 每5分钟快讯 ["每 5 分钟快讯监控 (telegraph_monitor)"]
        F1["财联社/见闻/同花顺/富途"] --> FDB[("SQLite: news_flashes<br/>+ news_flashes_fts")]
    end

    subgraph 飞书检索与问答 ["飞书双向机器人消费双库"]
        Q["用户发送 '搜 小金属' 或自由提问"] --> BM25["双库 FTS5 BM25 毫秒级召回"]
        DB --> BM25
        FDB --> BM25
        BM25 --> Reply["返回研报+电报搜索卡 / 注入 DeepSeek 生成交易台风格解答"]
    end
```

---

## 3. 命令行与飞书使用方式

```powershell
# 手动触发一次三源深度长文增量同步（首次约 15~25 秒，二次无新文仅需 1~2 秒）
.\.venv\Scripts\python.exe main.py run depth_sync

# 一次性回溯拉取最近 90 天历史深度研报与长文（带 0.35~0.75s 礼貌限速防封 IP 与双层断点续传）
.\.venv\Scripts\python.exe scripts\backfill_depth_history.py
```

在服务器 Docker 容器后台挂起执行 90 天历史回溯（断开 SSH 仍持续运行，随时可看日志）：

```bash
docker compose up -d
docker exec -d agents-runner python scripts/backfill_depth_history.py
docker logs -f agents-runner
```

在飞书聊天窗口中：
* 发送 **`搜 小金属`** / **`研报 AI制药`** / **`搜 追风交易台`**：0 Token 毫秒级返回匹配的深度研报（带 PDF 原件链接）与历史电报；
* 发送任意自然语言提问（如 **`高盛怎么看茅台渠道改革？`**）：机器人自动从 `FTS5` 双库召回匹配的深度长文与实时电报喂给 DeepSeek 作答。
