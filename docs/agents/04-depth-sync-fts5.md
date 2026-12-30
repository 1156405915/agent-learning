# 04 - 三源深度长文同步、90天历史回溯与 AI 向量混合检索引擎 (`depth_sync` + `Hybrid RAG`)

## 1. 设计背景：从“快讯感知”升级到“深度研报语义知识库”

7×24 短电报（`telegraph_monitor`）解决的是**“第一时间捕捉突发催化”**，而真正支撑交易决策需要券商深度测算、产业链调研与外资投行视角。为此本模块构建了 `depth_sync` 每小时增量同步引擎（`0 * * * *`），自动汇聚三大**零交叉重复**的高含金量免费信源：

1. **东方财富 · 持牌券商行业深度研报 (`em_report`)**：提取完整投资要点正文，并 100% 附带 **官方原版 PDF 报告直达链接**；
2. **第一财经 · 一线记者产业深度长文 (`yicai`)**：自动剔除短讯，仅收录 700 字以上的深度产业调查特稿；
3. **华尔街见闻 · 免费宏观与科技长文 (`wscn_depth`)**：自动过滤付费锁文，精准识别并加冕 👑 **`is_trading_desk=1`**（命中 **《追风交易台》及高盛、摩根士丹利、瑞银、摩根大通、美银等外资大行研报拆解**，数据库中享受**永久保留特权**）。

---

## 2. 检索架构演进：为什么升级为 `BAAI/bge-m3` 语义向量 + `FTS5` 混合检索（Hybrid RAG）？

### 第一阶段（纯 `FTS5` 字面词频检索）遇到的真实瓶颈
虽然自研的「汉字单字位置词元 + `FTS5` 相邻短语 `BM25`」解决了 `SQLite trigram` 搜不出 1~2 字中文词（如“钨”、“芯片”、“茅台”）的问题，但在飞书真实对话中暴露了字面检索的天然天花板：
* 当用户随口输入 **`"版块 消费呢"`**、**`"大家不敢花钱利好什么"`**、**`"出海链逻辑变了吗"`** 时，正式券商研报里写的是 *“食品饮料”*、*“11月社零数据”*、*“内需以旧换新”*——字面完全不重合，纯 `FTS5` 会直接返回 **`0` 命中**；
* 若靠人工编写停用词正则或手写行业同义词表，只能头疼医头，换一种口语问法立刻失效。

### 第二阶段（当前生产态）：`BAAI/bge-m3` 段落切片向量为主 + `FTS5` 代码精确为辅（Weighted RRF）

```mermaid
flowchart TB
    subgraph Ingest["入库与智能向量化流水线 (depth_sync / backfill)"]
        RAW["三源深度长文 + 7×24 高优电报"] --> CHUNK["自然段落语义切片器 (core/embedding.py)<br/>900字/片 + 120字重叠，最多6片/篇<br/>每片自动注入【来源｜行业｜机构｜标题】前缀"]
        CHUNK --> API["硅基流动免费 Embedding API<br/>BAAI/bge-m3 (1024维, 20条/批自动退避重试)"]
        API --> NORM["L2 单位向量归一化 + float16 压缩 (2KB/片)"]
        NORM --> SQLITE[("SQLite WAL (data/news.db)<br/>• depth_article_vectors + depth_articles_fts<br/>• news_flash_vectors + news_flashes_fts")]
    end

    subgraph Query["飞书查询期 Hybrid RAG 混合召回 (<15ms 本地矩阵检索)"]
        USER["用户飞书输入<br/>'版块 消费呢' / '301536 算力研报'"] --> QEMB["BAAI/bge-m3 编码查询向量"]
        QEMB --> VEC["主路 (权重 1.0): NumPy 4096行分块流式余弦内积<br/>峰值内存 <25MB，按文章聚合最高分切片 matched_chunk"]
        USER --> FTS["辅路 (权重 0.45): FTS5 精确短语匹配<br/>锁定 301536 / HBM3e 等精确代码与型号"]
        SQLITE --> VEC & FTS
        VEC & FTS --> RRF["加权倒数排名融合 (Weighted RRF)<br/>纯中文口语提问仅采信高相似向量，彻底屏蔽字面噪音"]
        RRF --> LLM["将研报【开篇导读 + 高相似命中段落 matched_chunk】<br/>喂给 DeepSeek 生成交易台风格回答"]
    end
```

### 核心工程优势
1. **研报中后段核心数据不再被截断丢失**：一篇 5,000 字研报被切为多个 `900` 字语义切片分别建向量；检索命中后，直接把得分最高的那一段 `matched_chunk`（如第 4 页的供需测算表）精准抽出喂给 DeepSeek，回答质量大幅跃升。
2. **4G 内存 + 40G 硬盘极致友好**：无需部署吃 1.5G+ 内存的 Milvus/Qdrant；`float16` 压缩后 **30,000 条向量仅占 ~58MB 磁盘**，`NumPy` 流式分块内积峰值内存 **`< 25MB`**、本地计算耗时 **`< 10ms`**。
3. **热启动与平滑降级双保险**：首次配置 `EMBEDDING_API_KEY` 提问时若向量表尚空，自动热启动编码近期核心文章确保开箱即用；若未配向量密钥或远端网络异常，自动无感降级回 `FTS5` 检索并在卡片底部如实标注。

---

## 3. 历史 90 天研报回溯与存量向量一键回填

针对新部署或首次开启向量检索的场景，项目在 `scripts/` 下提供了两个**支持礼貌限速与断点续跑**的配套脚本（采用 SQLite WAL 模式，可与线上运行中的 `agents-runner` 容器安全并发写入同一个 `data/news.db`）：

### 脚本 A：回溯最近 90 天三大信源历史深度研报 (`scripts/backfill_depth_history.py`)
* **默认范围**：东财券商行业研报回溯 **90 天** + 华尔街见闻免费深度（含《追风交易台》）回溯 **90 天** + 第一财经拉满官网最大可回溯页深；
* **防封 IP 保护**：单连接串行抓取、每篇随机休眠 `0.35~0.75s`、每 120 篇主动轮换 `requests.Session` 防 `SSLEOFError`、遇 `429/5xx` 自动指数退避；
* **双层断点续传**：`data/backfill_checkpoint.json` 记录日期游标与已排查空壳哈希 + `depth_articles.url` 唯一索引兜底，随时中断、随时接着跑。

### 脚本 B：存量历史长文与高优快讯批量向量化 (`scripts/backfill_embeddings.py`)
* 自动扫描库内尚未生成 `BAAI/bge-m3` 向量的深度长文与非噪音电报（`S/A/B` 级及有效快讯），按每批 20 条安全切片请求硅基流动接口并落盘；
* 已生成过向量的记录 `0` 重复请求，可随时在 `backfill_depth_history.py` 运行期间或结束后执行。

### 常用执行命令

```bash
# 1. 服务器后台静默回溯 90 天历史深度研报与追风交易台长文
docker exec -d agents-runner python scripts/backfill_depth_history.py

# 2. 服务器后台一键补齐全部存量长文与高优快讯的 BAAI/bge-m3 语义向量
docker exec -d agents-runner python scripts/backfill_embeddings.py

# 3. 在飞书私聊机器人发送以下指令即可实时查看入库与向量覆盖进度：
#    知识库
```
