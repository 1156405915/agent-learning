# 单容器多 Agent 与 Hybrid RAG 投研底座架构（v2.0）

针对个人量化与投研服务器常见的 **`2核 4G 内存 + 40G 硬盘`** 资源约束，若沿用传统的「Dify 全家桶 + RSSHub + Milvus/Qdrant 独立向量库 + 多业务容器」方案，仅空载内存就会吃掉 `3.5GB+`，极易触发宿主机 OOM 死机或磁盘爆满。

本项目在 **v2.0 架构** 中彻底解耦了重内存中间件，仅用 **1 个轻量级 Python 容器（`agents-runner`，常驻内存 `< 180MB`）+ 1 个单文件 `SQLite (WAL)` 数据库**，同时承载了 **7×24 实时快讯监控、三源深度研报同步、AI 语义向量混合检索（Hybrid RAG）、飞书长连接双向指令中心与全市场量化选股/做 T 引擎**。

---

## 一、v2.0 全景系统架构图

```mermaid
flowchart TB
  subgraph Sources["外部公开与官方数据源（原生直连免中间件）"]
    S_FLASH["7×24 实时电报四源<br/>财联社 / 华尔街见闻 / 同花顺 / 富途"]
    S_DEPTH["三大深度投研信源<br/>东财券商研报(含PDF) / 第一财经深度 / 见闻长文(含追风交易台)"]
    S_MKT["A 股行情与财务接口<br/>腾讯实时盘口&分时 / 新浪概念 / 东财年报&季报"]
  end

  subgraph Runner["Docker 单容器: agents-runner (python main.py serve)"]
    subgraph Thread1["主线程: APScheduler 定时调度引擎 (schedules.yaml)"]
      AG_TEL["telegraph_monitor (*/5 * * * *)<br/>四源采集 -> 规则初筛 -> LLM定级 -> S/A级推送"]
      AG_DEP["depth_sync (0 * * * *)<br/>URL差集比对 -> 正文清洗 -> 追风交易台标记"]
    end

    subgraph Thread2["守护线程: FeishuBotServer (lark-oapi WebSocket)"]
      WS["WebSocket 长连接监听<br/>message_id 幂等防重 (<1ms ACK)"]
      POOL["异步指令工作池 (3 Workers)<br/>做T卡 / 持仓排雷 / 全A选股 / 语义秒搜 / 自由问答"]
      WS --> POOL
    end

    subgraph Core["core/ 公共基础设施与 Hybrid RAG 检索引擎"]
      EMB["core/embedding.py<br/>研报段落切片 + BAAI/bge-m3 向量化 (float16 L2归一化)"]
      HYB["Hybrid RAG 混合检索 (news_db.py)<br/>NumPy 分块矩阵余弦检索 (主) + FTS5 精确代码 (辅) -> 加权 RRF"]
      LLM["core/llm.py<br/>DeepSeek Chat / JSON Batch 客户端"]
      FS["core/notify/feishu.py<br/>飞书彩色交互卡片通知器"]
    end

    subgraph Quant["quant/ & scripts/ 量化与离线回溯工具"]
      Q_T0["intraday_t0_helper.py<br/>CDP+ATR+VWAP 做T网格 & 1分钟回放"]
      Q_SC["strategy6_smallcap_jan_apr.py<br/>全A股 ~3,950只双盈利小市值扫描"]
      SC_BF["backfill_depth_history.py (90天研报断点回溯)<br/>backfill_embeddings.py (存量向量批量回填)"]
    end
  end

  subgraph Storage["宿主机持久化目录 ./data (唯一读写挂载点)"]
    DB[("SQLite WAL: data/news.db<br/>• news_flashes + news_flash_vectors + _fts<br/>• depth_articles + depth_article_vectors + _fts<br/>• portfolio_holdings (个人持仓)")]
    QCACHE["data/quant_cache/<br/>财报排雷与概念缓存"]
  end

  subgraph CloudAI["云端推理与交互终端"]
    API_EMB["硅基流动 Embedding API<br/>BAAI/bge-m3 (1024维免费)"]
    API_LLM["DeepSeek API<br/>deepseek-chat"]
    FEISHU["飞书客户端 (手机 / PC)<br/>实时重磅红橙卡片 & 双向对话"]
  end

  S_FLASH --> AG_TEL
  S_DEPTH --> AG_DEP & SC_BF
  S_MKT --> Q_T0 & Q_SC

  AG_TEL --> LLM & EMB & FS & DB
  AG_DEP --> EMB & DB
  SC_BF --> EMB & DB

  FEISHU <-->|"WSS 双向长连接 / HTTPS 卡片"| WS & FS
  POOL --> Q_T0 & Q_SC & HYB & LLM & FS
  Q_SC --> QCACHE

  HYB <--> DB
  HYB --> EMB
  EMB -->|"HTTPS /v1/embeddings"| API_EMB
  LLM -->|"HTTPS /v1/chat/completions"| API_LLM
```

---

## 二、五大核心架构设计决策（Why）

### 1. 为什么采用 `SQLite (float16) + NumPy + FTS5` 构建 Hybrid RAG，而不部署 Milvus / Qdrant？
* **资源账本对比**：独立部署 Milvus 或 Qdrant 至少常驻占用 `1GB ~ 2GB` 内存；而在现有的 `SQLite` 中存储 L2 归一化后的 `1024` 维 `float16` 向量，单条向量仅占 **`2 KB`**——**3 万条研报段落切片 + 高价值电报总计仅占约 `58 MB` 硬盘**，容器常驻额外内存为 **`0 MB`**。
* **毫秒级流式矩阵检索**：检索时通过 `NumPy` 按 `4096` 行分块流式读取并计算矩阵内积（`mat @ query_vec`），峰值瞬时内存严格封顶在 **`< 25 MB`**，3 万条向量检索耗时 **`< 10 毫秒`**。
* **为什么必须是「AI 向量为主 + FTS5 为辅」的混合检索（Weighted RRF）？**
  * **纯 FTS5 字面检索的缺陷**：用户口语化提问（如 `版块 消费呢`、`大家不敢花钱利好什么`）与正式券商研报（写的是 `食品饮料`、`社零数据`、`内需提振`）字面完全不同，纯关键词搜索会出现 `0` 命中，靠人工维护同义词表也无法穷举；
  * **纯向量检索的短板**：稠密向量对 6 位数字股票代码（如 `301536`）或特定芯片型号（如 `HBM3e`）容易产生语义模糊；
  * **加权 RRF 融合**：主路（权重 `1.0`）使用硅基流动免费的 **`BAAI/bge-m3`** 理解任意自然语言提问并精确定位长研报中得分最高的核心段落切片（`matched_chunk`）；辅路（权重 `0.45`）仅在命中精确代码/专有名词时予以提权兜底，彻底兼顾语义泛化与代码精确度。

### 2. “快慢双库”情报协同架构
* **快流（`telegraph_monitor`，每 5 分钟）**：原生直连财联社、华尔街见闻、同花顺、富途四大快讯流（100% 补齐官方详情页 URL 与源站编辑标红 `is_vip` 标记）。经「SHA1 指纹去重 -> 本地零成本黑白名单与 Bigram 跨平台查重 -> DeepSeek 批量定级推演板块」三级漏斗后，仅 `S/A` 级推送飞书，并对所有非噪音电报自动生成包含【受影响板块+传导逻辑】的语义向量。
* **慢流（`depth_sync`，每 1 小时）**：0 Token 增量同步东财持牌券商行业研报（附官方 PDF）、第一财经深度特稿、华尔街见闻免费长文（自动加冕 `is_trading_desk=1` 标记 **《追风交易台》及高盛/大摩/瑞银等外资大行研报拆解**）。入库后自动按 `900` 字自然段落切片（注入来源/行业/机构/标题前缀）并写入 `depth_article_vectors`。

### 3. 单容器双线程共生：无需公网 IP 与域名实现双向交互
在 `python main.py serve` 进程内：
* **主线程**运行 `APScheduler`，通过异常隔离包装器 `_safe_scheduled_run` 调度所有定时任务（单个任务网络超时绝不拖垮容器，内置 `max_instances=1` 防重叠）；
* **后台守护线程**绑定独立 `asyncio` 事件循环运行飞书官方 `lark-oapi` WebSocket 客户端，容器主动向外连接飞书网关，**零公网端口暴露、零 SSL 证书维护、零反向代理**，安全且响应延迟低于 100ms。

### 4. 只读代码热挂载（`:ro`）与读写数据隔离（`./data`）
在 `docker-compose.yml` 中：
* `./core`、`./agents`、`./quant`、`./scripts`、`./main.py`、`./schedules.yaml` 全部以 **`:ro`（只读）** 挂载——日常在服务器上 `git pull` 修改策略、提示词或定时配置后，**无需漫长的 `docker compose build`，只需 `docker compose restart`（3 秒）即刻生效**（仅当 `requirements.txt` 新增第三方包时才需 `--build`）。
* 所有运行时写入（`data/news.db` 及其 `.db-wal`、断点文件 `data/backfill_checkpoint.json`、量化财报缓存 `data/quant_cache/`）100% 收敛至宿主机 `./data` 目录；量化脚本内置可写性自动探测，在容器只读挂载环境下自动无缝切换缓存至 `/app/data/quant_cache`。

### 5. 40G 小硬盘永久免维护防爆设计
系统每日凌晨 `03:00` 空闲窗口自动执行分级 TTL 轮转与 `PRAGMA wal_checkpoint(TRUNCATE)`，并同步清理 `FTS5` 与向量子表孤儿记录：

| 数据类别 | 保留周期 | 业务原因 |
|---|---|---|
| 盘口异动流水账 / 噪音 (`RULE_SKIPPED` / `NOISE`) | **30 天**（且不生成向量） | 仅留短期备查，节省 80% 向量与存储空间 |
| 普通一般快讯 (`B` 级) | **365 天** | 满足一年内行业事件回溯 |
| 重磅催化快讯 (`S` / `A` 级及已推送飞书记录) | **永久保留** | 核心历史催化资产，体积占比极小 |
| 普通深度文章与行业研报 (`is_trading_desk=0`) | **540 天（1.5 年）** | 覆盖完整跨年度行业景气周期 |
| 👑《追风交易台》与外资投行研报精解 (`is_trading_desk=1`) | **永久保留** | 高盛/大摩/瑞银等高价值深度资料永久沉淀 |
| Docker 容器标准输出日志 (`json-file`) | **`20MB × 3 = 60MB` 封顶** | 杜绝长期运行容器日志撑爆系统盘 |

---

## 三、标准扩展规范：如何 3 步新增一个定时 Agent？

1. **实现业务入口**：在 `agents/<your_agent>/agent.py` 中编写 `run(settings=None, *, dry_run=False, collect_only=False) -> str`，直接复用 `core.config`、`core.llm.LLMClient`、`core.embedding.EmbeddingClient`、`core.storage.news_db.NewsRepository` 与 `core.notify.feishu.FeishuNotifier`。
2. **注册 Agent 元信息**：在 `agents/registry.py` 的 `AGENT_REGISTRY` 中登记一行 `AgentSpec`。
3. **配置 Cron 并重启**：在 `schedules.yaml` 中开启 `enabled: true` 与 `cron` 表达式，本地跑通 `python main.py run <your_agent> --dry-run` 后，服务器执行 `git pull && docker compose restart` 即可上线。
