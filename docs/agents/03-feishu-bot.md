# 03 - 飞书长连接网关与 DeepSeek Tool-Calling 主脑 (`core/bot` + `agents/assistant`)

## 1. 架构升级：彻底废除硬编码正则，统一为原生 Function Calling 智能体

早期聊天机器人采用“长串 `if-else + 正则匹配`”路由指令，不仅稍微换句自然语言就失灵，而且各个工具之间彼此割裂、没有多轮上下文记忆。

重构后，系统按职责彻底拆分为 **「纯消息传输网关 + 交互式工具调度主脑」** 两层：
* **`core/bot/feishu_ws.py`（纯飞书 WebSocket 网关，`<140` 行）**：只负责维持飞书官方 `lark-oapi` 长连接、`message_id` 幂等防重（`<1ms` 返回 ACK）、单例复用 `NewsRepository` 与 `FeishuNotifier`，不含任何股票或新闻业务代码。
* **`agents/assistant/`（DeepSeek Tool-Calling 投研主脑）**：
  * `agent.py`：基于 OpenAI 原生 `tools` 协议的多步工具调度循环（最多 4 轮），内置 **`ThreadPoolExecutor` 多工具真并发执行**（同轮多工具耗时压缩至单工具耗时）以及 **工具大体积 JSON 结构化预算裁剪与跨步自动瘦身**（保留代码/价格/链接骨架，折叠历史已读长文段落）；
  * `tools.py`：8 大原子工具注册箱，内置毫秒级 **中文证券简称/拼音 ➔ 精确 6 位代码反查器**（对接本地持仓与腾讯官方智能证券检索接口，彻底杜绝大模型猜错代码）；
  * `memory.py`：按 `chat_id` 隔离的线程安全环形短期记忆（保留最近 6 轮对话，30 分钟空闲自动过期释放内存），天然支持 *“刚刚选出的第一只票怎么做T？”* 等连续追问。
  * 👉 **关于 `agents/assistant` 主脑内部完整工作流、并发与 JSON 瘦身机制及 8 大工具参数详情，请阅读专页：[05 - 交互式投研与量化主脑 Agent 深度拆解](05-assistant-agent.md)**。

```mermaid
sequenceDiagram
    participant U as 飞书用户 / 本地 main.py chat
    participant GW as FeishuBotServer 纯收发网关
    participant Mem as SessionMemory (最近6轮记忆)
    participant Brain as DeepSeek 主脑 (agents/assistant/agent.py)
    participant Tools as AssistantToolkit 8大原子工具箱

    U->>GW: "星宸科技现在能做T吗？顺便看看最近有没有相关研报"
    GW->>Brain: handle_message(text, session_id=chat_id)
    Brain->>Mem: 读取当前会话历史上下文
    Brain->>Tools: 并行 tool_calls: get_intraday_t0_plan("星宸科技") + search_raw_news_and_reports("星宸科技 端侧AI")
    Tools-->>Brain: 返回 301536 实时现价/VWAP/v2.0五档网格 + BAAI/bge-m3 召回的一手研报段落与PDF链接
    Brain->>Mem: 写入本轮问答摘要
    Brain-->>GW: 返回结构化 AssistantReply 卡片
    GW->>U: 推送飞书彩色交互式 Markdown 卡片
```

---

## 2. 挂载的 8 大原子工具箱（以后新增策略只需在 `tools.py` 加一个函数）

| 工具名称 (`tools.py`) | 核心能力 | 自然语言触发示例（无需背任何固定指令格式） |
| :--- | :--- | :--- |
| **`get_intraday_t0_plan`** | 查实时盘口、分时黄线偏离、近36h新闻联动与 v2.0 自适应五档做T区间（ETF 自动 3 位小数） | `301536` / `通信ETF` / `天赐材料现在适合低吸做T吗` |
| **`get_portfolio_overview`** | 汇总全部持仓实时市值、总浮盈亏、各自 v2.0 做T位与最新个股资讯 | `持仓` / `帮我体检一下现在的持仓` |
| **`manage_portfolio_holding`** | 新增、更新或清仓移除持仓标的（支持直接说中文股票名） | `刚以 0.37 买了 10000 份通信ETF` / `把星宸科技清仓了` |
| **`search_raw_news_and_reports`** | `BAAI/bge-m3` 纯向量检索一手券商深度研报段落（带 PDF 链接）与 7×24 电报原文 | `最近消费复苏有什么研报` / `查下小金属近两天的催化` |
| **`get_recent_telegraphs`** | 查看近 24 小时重点电报或现场强制刷新四源快讯 | `今天有什么重磅快讯` / `帮我刷新一下最新电报` |
| **`run_smallcap_screener`** | 跑策略⑥：全 A 股 ~3,950 只年报+季报双盈利排雷小市值选股 | `跑一下小市值选股，要前8只` |
| **`run_mainline_screener`** | 跑全市场 Top 3 持续主线板块或定向概念低乖离核心股掘金雷达 | `今天全市场最强的主线板块是什么` / `穿透一下机器人板块` |
| **`get_knowledge_base_status`** | 查看本地研报/电报库总量、向量覆盖进度及前后台双模型路由配置 | `知识库状态` / `向量回填完没有` |

*(注：发送 `清空记忆` 或 `reset` 可随时重置当前聊天窗口的多轮上下文。)*

---

## 3. 本地终端免飞书调试与线上运行命令

```powershell
# 1. 本地终端直接单句测试 Agent 工具调度（无需打开飞书）
.\.venv\Scripts\python.exe main.py chat "通信ETF现在怎么做T？"

# 2. 本地终端进入多轮交互对话模式（测试连续追问与多工具联动）
.\.venv\Scripts\python.exe main.py chat

# 3. 本地单独启动飞书长连接网关
.\.venv\Scripts\python.exe main.py bot
```

线上服务器热更新（顶层挂载目录未变，无需重新 `build`）：
```bash
git pull
docker compose restart
```
