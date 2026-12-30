# 03 - 飞书长连接双向指令中心 (`core/bot/feishu_ws.py`)

## 1. 架构亮点：单容器“定时主动推 + AI 语义向量随问随答”同进程共生

借助飞书官方 `lark-oapi` SDK 的 **WebSocket 长连接订阅模式**，系统**无需购买公网域名、无需配置 SSL 证书或内网穿透**，只要容器能访问外网即可实时接收飞书私聊或群聊 `@机器人` 指令。

在 `python main.py serve` 常驻模式下，单个 Docker 容器通过双线程协同运行：
* **主线程 (`APScheduler`)**：按 `schedules.yaml` 每 5 分钟采集四源电报、每 1 小时增量同步三大深度研报信源并自动构建 `BAAI/bge-m3` 语义向量；
* **后台守护线程 (`feishu-ws-daemon`)**：独立绑定线程级 `asyncio` 事件循环维持飞书 WebSocket 长连接；收到消息后 **1 毫秒内** 完成 `message_id` 幂等防重并分发至 `3-Worker` 异步线程池，绝不因全市场选股或大模型推理阻塞心跳触发飞书重推。

```mermaid
sequenceDiagram
    participant U as 手机/PC 飞书用户
    participant FS as 飞书开放平台 (WebSocket)
    participant WS as FeishuBotServer (守护线程)
    participant Pool as 异步指令线程池 (3 Workers)
    participant Emb as 硅基流动 BAAI/bge-m3
    participant DB as SQLite (向量库 + FTS5 + 持仓表)
    participant LLM as DeepSeek Chat

    U->>FS: 发送 "版块 消费呢" / "搜 大家不敢花钱利好谁" / "301536" / "选股"
    FS->>WS: P2ImMessageReceiveV1 事件帧
    WS->>WS: message_id 幂等防重 (<1ms 返回 ACK)
    WS->>Pool: 异步分发指令路由
    alt 自由投研提问 / 语义搜索
        Pool->>Emb: 将自然语言提问编码为 1024 维查询向量
        Pool->>DB: NumPy 流式矩阵余弦检索 + FTS5 代码加权 RRF 融合
        DB-->>Pool: 返回最匹配的 3 篇研报核心段落切片 + 10 条历史电报
        Pool->>LLM: 注入精准研报证据切片生成交易台风格回答
    else 量化做T / 持仓体检 / 全市场选股
        Pool->>DB: 读写持仓表 & data/quant_cache 财报缓存 + 拉取实时盘口
    end
    Pool->>U: 原路推送飞书彩色交互式 Markdown 卡片
```

---

## 2. 支持的全部飞书快捷指令速查

| 指令类型 | 发送示例 | 机器人执行动作 |
| :--- | :--- | :--- |
| **帮助菜单** | `帮助` / `菜单` / `你好` | 返回完整快捷指令蓝色导航卡片 |
| **AI 投研自由问答 (Hybrid RAG)** | `版块 消费呢` / `大家不敢花钱利好什么` / `高盛怎么看茅台` | 自动经 **`BAAI/bge-m3` 语义向量 + FTS5 混合引擎** 召回最契合的 3 篇研报核心段落切片与 10 条相关电报，交由 DeepSeek 生成有据可依的交易台风格解答 |
| **双库语义秒搜** | `搜 消费复苏` / `研报 算力紧缺` / `搜 301536` | 不调用生成式 LLM，直接用 `BAAI/bge-m3` + `FTS5` 秒搜深度研报（展示余弦相似度、命中片段与官方 **📄PDF 研报直达链接**）与历史电报 |
| **知识库与向量状态** | `知识库` / `向量` / `向量状态` | 实时查看本地深度研报总篇数（含👑追风交易台篇数）、语义切片向量覆盖率与快讯向量化进度 |
| **个股做 T 作战卡** | `301536` 或 `做T 301536 1000` | 秒算实时现价、分时黄线（VWAP）乖离率与第一/第二高抛低吸挂单价（已录持仓自动计算账面浮盈亏） |
| **录入/更新持仓** | `持仓 301536 1000 90.5` | 自动拉取证券名称，保存或更新持仓股数与成本价至本地 `SQLite` |
| **持仓体检与排雷** | `持仓` / `我的持仓` / `排雷` | 一键汇总全部持仓实时总市值、总浮盈亏、各自做 T 高低位及最新个股新闻标题 |
| **移除已清仓股** | `清仓 301536` | 从本地 `SQLite` 持仓表中移除指定证券代码 |
| **全 A 股小市值选股** | `选股` 或 `选股 10` | 扫描全 A 股 ~3,950 只非 ST 股，输出最小市值 + **最新年报 & 最新季报双重扣非盈利排雷** Top N 及所属行业概念（容器内自动缓存至 `/app/data/quant_cache`） |
| **查阅/刷新快讯** | `快讯` 或 `刷新快讯` | 查看库内近期 `S/A/B` 级核心电报，或现场触发四源抓取 + DeepSeek 定级汇总 |

---

## 3. 环境变量与飞书开放平台配置要点

### `.env` 关键配置项
```env
# 生成式回答与快讯定级模型（DeepSeek）
LLM_API_KEY=sk-你的DeepSeek密钥
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

# AI 语义向量检索模型（推荐硅基流动永久免费的 BAAI/bge-m3）
EMBEDDING_API_KEY=sk-你的硅基流动免费密钥
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3

# 飞书开放平台自建应用凭证
FEISHU_APP_ID=cli_xxx
FEISHU_APP_SECRET=xxx
ENABLE_FEISHU_BOT=true
```

### 飞书开放平台一次性必配清单
1. **应用能力**：添加 **「机器人」**。
2. **权限管理**：开通 `im:message:send_as_bot`、`im:message.p2p_msg:readonly`、`im:message.group_at_msg:readonly`。
3. **事件与回调**：订阅方式选择 **「使用长连接接收事件」**（需先启动容器或本地 `python main.py bot` 建立连接后再点保存），并添加事件 **`接收消息 v2.0 (im.message.receive_v1)`**。
4. **版本发布与单实例原则**：修改权限/事件后务必 **创建版本并发布**；同一 `FEISHU_APP_ID` 仅保留 **1 个** 在线进程，避免多消费者随机抢消息。
