# 05 - 交互式投研与量化主脑 Agent 深度拆解 (`agents/assistant`)

`agents/assistant` 是本项目的**交互式核心大脑**。它没有依赖 LangChain 等厚重黑盒框架，而是用约 **600 行纯原生 Python 代码** 从零构建了一套轻量、透明、生产级的 **Function Calling（工具调度）智能体引擎**，将项目的「A 股实时量化引擎」与「本地 `BAAI/bge-m3` 纯净原文向量库」彻底融为一体。

---

## 一、架构定位与模块组成

整个交互层遵循 **「通道与大脑彻底解耦」** 的设计原则：无论消息来自手机飞书 WebSocket 网关，还是来自服务器/本地终端 `python main.py chat`，最终都进入同一个 `InvestmentAssistantAgent` 实例。

```text
agents/assistant/
├── __init__.py     # 导出 InvestmentAssistantAgent 与标准化响应对象 AssistantReply
├── agent.py        # 核心推理引擎：ReAct/Function-Calling 多步循环、多线程并发执行、两级 JSON 预算瘦身
├── tools.py        # 原子工具箱：8 大量化与情报工具 Schema 定义、执行分发与中文证券名零幻觉解析器
└── memory.py       # 短期会话记忆：按 session_id (如飞书 chat_id) 隔离的线程安全环形队列 (TTL 自动回收)
```

| 协作模块 | 职责边界 |
| :--- | :--- |
| **`core/bot/feishu_ws.py`** | 纯消息收发通道（`<140` 行）：只负责飞书长连接心跳、`message_id` 防重与卡片发送，零业务逻辑 |
| **`core/llm.py`** | 提供 `chat_with_tools()` 原生 OpenAI `tools` 协议通信、失败退避重试与 `<think>` 标签清洗 |
| **`agents/assistant/`** | **主脑本体**：管理会话记忆、理解用户自然语言意图、并发/多步调度工具、控制上下文体积并生成投研结论 |
| **`quant/*` & `news_db.py`** | 纯底层算法与纯净一手数据层：被 `tools.py` 按需反向调用 |

---

## 二、核心工作流全生命周期（它是如何思考与运转的？）

当你在飞书或终端发出任意一句话时，`InvestmentAssistantAgent.handle_message()` 会按以下 **6 个阶段** 严密运转：

```mermaid
flowchart TD
    A["用户输入任意自然语言或代码<br/>(如: '星宸科技现在能做T吗，顺便看看近期研报')"] --> B["阶段 1: 入口预处理与会话加载<br/>• 识别 '清空记忆/reset' 快捷重置<br/>• 从 SessionMemory 加载当前 chat_id 最近 6 轮对话"]
    B --> C["阶段 2: 组装动态上下文<br/>注入实时系统时间 + 行为准则 System Prompt + 历史对话 + 当前问题"]
    C --> D["阶段 3: DeepSeek 主脑推理 (step = 1..4)<br/>调用 chat_with_tools() (第 4 步自动摘除 tools 强制收敛总结)"]
    D --> E{"模型是否返回 tool_calls？"}

    E -- "否 (信息已齐备)" --> I["阶段 6: 记忆回写与主题卡片封装<br/>• 将本轮问答摘要写入 SessionMemory<br/>• 按调用的工具链自动匹配卡片颜色与标题并返回"]

    E -- "是 (需调取外部实时数据)" --> F{"当前是否进入第 2+ 步多跳推理？"}
    F -- "step >= 2" --> G["阶段 4a: 跨步历史工具上下文自动瘦身<br/>将上一步已读完的大体积 role=tool JSON 折叠至 <=1100 字骨架"]
    F -- "step == 1" --> H
    G --> H["阶段 4b: 单工具直跑 / 多工具多线程并发执行<br/>• 1 个工具：当前线程零开销直跑<br/>• >=2 个工具：ThreadPoolExecutor(4) 并发执行并按原 ID 顺序归并<br/>• 并发进度锁：同轮最多只发 1 条飞书等待轻提示"]
    H --> J["阶段 5: 当步新鲜输出结构化预算裁剪 (<=5200 字)<br/>优先折叠超长正文字段，100% 保留代码/价格/标题/URL/PDF链接"]
    J --> D
```

### 三大关键工程机制详解

#### 1. 同轮多工具真并发执行（`_execute_tool_batch`）
* **解决痛点**：跨维度提问（如同时查实时盘口 + 检索本地向量库研报 + 查持仓）时，若串行等待多个网络 I/O 和矩阵检索，响应延迟会线性累加。
* **工作方式**：当 DeepSeek 在同一轮返回 `≥ 2` 个 `tool_calls` 时，主脑自动将其提交至常驻 `ThreadPoolExecutor(max_workers=4)` 并行拉取，同时通过线程锁 `_once_progress` 确保同一批次最多只向飞书发 **1 次** `⏳ 正在扫描...` 提示；全部完成后严格按原始 `tool_call_id` 顺序拼回 `messages`，总耗时等于最慢那一个工具的耗时。

#### 2. 两级结构化 JSON 预算控制（0 额外 LLM 延迟的上下文压缩）
* **第一级（当步新鲜输出 `<= 5,200` 字）**：工具刚跑完返回给当前步推理时，若 JSON 超出 `5,200` 字，`_shrink_json_structure` 只递归折叠 `raw_excerpt`、`raw_content` 等大段原文文本，**绝不截断 `code`、`name`、`url`、`pdf_url` 与价格数字**，且保证 100% 合法 JSON 语法。
* **第二级（跨步已消费输出 `<= 1,100` 字）**：当任务需要多跳串联（例如第 1 步先跑全市场主线扫描拿到几千字结果 ➔ 第 2 步挑出龙头股继续查做 T 和研报）时，在进入第 2 步前，`compact_consumed_tool_messages` 会自动把第 1 步**已经被大模型读完消费过**的 `role="tool"` 大 JSON 原地折叠成 `<= 1,100` 字的高密度骨架，释放 80%~90% 的冗余字符。

#### 3. 零幻觉中文证券简称解析器（`resolve_security_code`）
* 大模型凭记忆背冷门 A 股或场内 ETF 的 6 位代码极易出错。因此 System Prompt 强制要求模型**原样传递用户口中的中文名（如 `'星宸科技'`、`'通信ETF'`）**，由 `tools.py` 按三级优先级毫秒级精确反查：
  1. 字符串中已含 6 位数字代码 ➔ 直接提取；
  2. 本地 `portfolio_holdings` 个人持仓表名称匹配 ➔ 命中即返；
  3. 腾讯官方证券智能检索接口（`smartbox.gtimg.cn`，`<30ms`）➔ 优先锁定 A 股（`GP`）、场内 ETF/LOF 与可转债代码。

---

## 三、已封装的 8 大原子工具全景清单

目前 `agents/assistant/tools.py` 已封装以下 **8 个即插即用的原子工具**，DeepSeek 可根据你的问题任意单独或组合调用：

### A. 实盘交易、持仓与量化选股工具（5 个）

| 工具名 | 参数 | 底层调用算法 | 返回核心内容与作用 |
| :--- | :--- | :--- | :--- |
| **`get_intraday_t0_plan`** | `symbol_or_name` (必填)<br/>`shares` (可选) | `quant/intraday_t0_helper.py` (v2.0) | 实时现价、分时黄线（`VWAP`）偏离率、近端纯日内中位振幅、`09:25` 今开+黄线动态重锚五档做 T 价位（**ETF 自动 3 位小数 `0.001` 精度**）、近 36h 关联原文催化、建议机动股数及已录持仓实时浮盈亏 |
| **`get_portfolio_overview`** | 无参数 | `news_db` 持仓表 + `intraday_t0_helper` + `ak.stock_news_em` | 全部持仓实时总市值、累计总浮盈亏，以及每只持仓股的现价、分时黄线、当日 v2.0 高抛/中轴/低吸位与最新一条个股专属新闻排雷 |
| **`manage_portfolio_holding`** | `action` (`upsert`/`remove`)<br/>`symbol_or_name`<br/>`shares`, `cost_price` | `resolve_security_code` + `news_db.upsert_holding` | 自然语言随时增、改、删个人持仓（如说 *“刚以 0.37 买了 1 万份通信ETF”* 或 *“把天赐材料清了”* 自动校验实时行情并持久化落库） |
| **`run_smallcap_screener`** | `top_n` (默认 6，1~15) | `quant/strategy6_smallcap_jan_apr.py` | 扫描全 A 股 `~3,950` 只非 ST 股，按总市值最小排序并逐一穿透核验 **最新年报营收≥1亿&扣非>0 + 最新季报扣非>0** 双重排雷，附所属行业概念与 1/4 月财报季空仓提醒 |
| **`run_mainline_screener`** | `concept_keyword` (可选，留空扫全市场) | `quant/mainline_screener.py` | **全市场模式**：筛出百亿成交+主力净流入+涨停梯队完整的 Top 3 持续主线行业及未涨停低乖离核心股（带铁血止损价与主营核验）；<br/>**定向模式**：穿透指定行业/新浪细分概念（如 `'半导体'`、`'机器人'`）的核心右侧标的 |

### B. 本地纯净原文向量库与系统状态工具（3 个）

| 工具名 | 参数 | 底层调用模块 | 返回核心内容与作用 |
| :--- | :--- | :--- | :--- |
| **`search_raw_news_and_reports`** | `query` (必填)<br/>`since_hours` (可选)<br/>`depth_limit`, `flash_limit` | `core/embedding.py` + `news_db.search_knowledge` | 使用 **`BAAI/bge-m3` 纯语义向量**（辅以精确代码 SQL 置顶与同题多样性去重），从本地库按需召回一手 **券商行业研报 / 👑《追风交易台》外资研报高相关原文段落（附官方 PDF 直达链接）** 与 7×24 电报原文 |
| **`get_recent_telegraphs`** | `force_refresh` (默认 `false`) | `news_db` + `agents/telegraph_monitor` | 查阅本地最近 24 小时已过筛的 `S/A/B` 级重点财经电报；当 `force_refresh=true` 时现场触发一次四源并发抓取与向量前置去重过筛 |
| **`get_knowledge_base_status`** | 无参数 | `news_db.get_vector_summary` + `Settings` | 实时汇总深度研报总篇数（含追风交易台篇数）、电报总条数、`BAAI/bge-m3` 向量化覆盖进度，以及后台门卫（`Qwen/Qwen3.5-4B`）与前台主脑（`deepseek-chat`）模型状态 |

---

## 四、三个典型实战工作流走读

### 场景 1：单轮双工具并发联动（盘口定量 × 一手研报定性）
* **你发送**：`“星宸科技现在适合做T吗？顺便看看最近有没有它的研报或催化”`
* **主脑内部流转**：
  1. **Step 1**：DeepSeek 识别出既要实时盘口做 T，又要近期一手情报，在单次响应中同时发出 2 个 `tool_calls`：`get_intraday_t0_plan("星宸科技")` + `search_raw_news_and_reports("星宸科技 301536 端侧AI芯片")`；
  2. **并发执行**：线程池同时拉取腾讯实时盘口算出 v2.0 五档网格，并从 SQLite 向量库检索高相似券商研报段落与 PDF 链接，总耗时仅约 `1.2 秒`；
  3. **Step 2**：DeepSeek 结合当前股价距第一高抛/低吸位的位置、分时黄线乖离率以及研报原文数据，输出一张「定量点位 + 定性催化 + 原文 PDF 链接」的综合卡片（卡片自动切为靛蓝色 `🧬 量化盘口 × 一手情报联动研判`）。

### 场景 2：多跳串联决策 + 跨步上下文自动瘦身
* **你发送**：`“帮我看看今天全市场最强的主线板块是什么，再把排第一那只核心股的做T区间和最近新闻拉出来”`
* **主脑内部流转**：
  1. **Step 1**：先调 `run_mainline_screener()`（自动先向飞书发一句 `⏳ 正在扫描全市场 Top 3 持续主线...`），拿到今日三大主线及候选核心股大 JSON；
  2. **Step 2**：DeepSeek 从 Step 1 结果中锁定排第一的核心股代码，紧接着并行发起 `get_intraday_t0_plan` + `search_raw_news_and_reports`；**此时引擎自动触发 `compact_consumed_tool_messages`，把 Step 1 已消费完的几千字选股大 JSON 折叠为 `<1,100` 字精简骨架**；
  3. **Step 3**：汇总主线背景、目标股买点形态、日内做 T 五档网格与一手新闻原文，一气呵成输出最终结论。

### 场景 3：基于 `SessionMemory` 的自然指代连续追问
* **第 1 轮你发**：`515880` ➔ 主脑调用 `get_intraday_t0_plan("515880")`，返回通信ETF国泰（`0.001` 三位小数精度）实时做 T 卡。
* **第 2 轮你追问**：`“刚在 0.368 买了 10000 份，帮我记到持仓里”` ➔ 主脑从 `SessionMemory` 历史上下文中直接定位“刚才聊的是 `515880`”，自动调用 `manage_portfolio_holding(action="upsert", symbol_or_name="515880", shares=10000, cost_price=0.368)` 完成入库。

---

## 五、如何给主脑新增一个工具？（3 步扩展 SOP）

后续你在 `quant/` 下写了任何新量化策略，只需修改 `agents/assistant/tools.py` **一个文件** 即可接入主脑：

1. **在 `TOOL_SCHEMAS` 列表追加一段函数描述字典**：写清工具名、适用场景 `description` 与参数类型；
2. **在 `AssistantToolkit` 中编写私有方法 `_tool_xxx(self, ...) -> dict`**：调用你的量化函数并返回结构化 Python `dict`；
3. **在 `AssistantToolkit.execute()` 中加一行路由分支**：本地运行 `python main.py chat "测试你的新策略问题"` 验证通过后，服务器 `git pull && docker compose restart` 即可在飞书直接对话调用。
