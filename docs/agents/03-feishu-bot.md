# 03 - 飞书长连接双向指令中心 (`core/bot/feishu_ws.py`)

## 1. 架构亮点：单容器“定时主动推 + 24h 随叫随到”同进程共生

借助飞书官方 `lark-oapi` SDK 的 **WebSocket 长连接订阅模式**，系统**无需购买公网域名、无需配置 SSL 证书或内网穿透**，只要容器能上网即可接收你的飞书私聊或群聊 `@机器人` 消息。

在 `python main.py serve` 常驻模式下，单个 Docker 容器内通过两个轻量线程协同工作：
* **主线程 (`APScheduler`)**：按 `schedules.yaml` 每 5 分钟自动采集快讯入库并推送 `S/A` 级重磅电报；
* **后台守护线程 (`feishu-ws-daemon`)**：绑定独立 `asyncio` 事件循环维持飞书 WebSocket 心跳；收到消息后 **1 毫秒内** 通过 `message_id` 幂等防重并投递至后台工作线程池，杜绝耗时任务导致飞书超时重推。

```mermaid
sequenceDiagram
    participant U as 手机/PC 飞书用户
    participant FS as 飞书开放平台 (WebSocket)
    participant WS as FeishuBotServer (守护线程)
    participant Pool as 异步指令线程池 (3 Workers)
    participant DB as SQLite (news.db + 持仓表)

    U->>FS: 发送 "301536" / "持仓" / "选股" / 提问
    FS->>WS: P2ImMessageReceiveV1 事件帧
    WS->>WS: message_id 幂等防重 (<1ms 返回 ACK)
    WS->>Pool: 异步分发指令任务
    Pool->>DB: 读写个人持仓 / 检索实时快讯库 / 调 AKShare & DeepSeek
    Pool->>U: 原路推送飞书彩色交互式 Markdown 卡片
```

---

## 2. 支持的全部飞书快捷指令速查

| 指令类型 | 发送示例 | 机器人执行动作 |
| :--- | :--- | :--- |
| **帮助菜单** | `帮助` / `菜单` / `你好` | 返回所有可用快捷指令蓝色导航卡片 |
| **个股做 T 作战卡** | `301536` 或 `做T 301536 1000` | 秒算实时现价、分时黄线（VWAP）乖离率与第一/第二高抛低吸挂单价（已录持仓自动带出浮盈亏） |
| **录入/更新持仓** | `持仓 301536 1000 90.5` | 自动拉取股票名称，保存/更新持仓股数与成本价至本地 `SQLite` |
| **持仓体检与排雷** | `持仓` / `我的持仓` / `排雷` | 一键汇总全部持仓实时市值、总浮盈亏、各自做 T 区间及最新个股新闻标题 |
| **移除已清仓股** | `清仓 301536` | 从本地 `SQLite` 持仓表中删除指定股票 |
| **全市场小市值选股** | `选股` 或 `选股 10` | 扫描全 A 股 ~3,950 只非 ST 股，输出最小市值 + 年报&季报双盈利 Top N 及所属概念 |
| **查阅/刷新快讯** | `快讯` 或 `刷新快讯` | 查看库内近期高优电报，或现场触发三源采集 + DeepSeek 定级汇总 |
| **AI 投研自由问答** | *任意自然语言提问* | 自动挂载 `SQLite` 库内最新实时财经快讯作为上下文，调用 DeepSeek 给出有据可依的分析 |

---

## 3. 飞书开放平台一次性必配清单

1. **应用能力**：添加 **「机器人」**。
2. **权限管理**：开通以下权限：
   * `im:message:send_as_bot`（以应用的身份发消息）
   * `im:message.p2p_msg:readonly` / `im:message.group_at_msg:readonly`（读取单聊与群聊 `@机器人` 消息）
3. **事件与回调**：订阅方式选择 **「使用长连接接收事件」**，并添加事件 **`接收消息 v2.0 (im.message.receive_v1)`**。
4. **版本管理与发布**：每次修改权限或事件后，必须 **创建新版本并发布** 方可生效。
5. **避免多进程抢连接**：同一 `FEISHU_APP_ID` 请确保只有 **1 个** 实例在线（停掉旧的 Dify 或临时测试脚本），否则飞书会在多个连接间随机分发消息。

---

## 4. 本地调试与线上运行命令

```powershell
# 本地单独前台调试飞书双向机器人
.\.venv\Scripts\python.exe main.py bot

# 线上 Docker 单容器同时托管【定时快讯监控 + 飞书双向指令中心】
docker compose up -d --build
```
