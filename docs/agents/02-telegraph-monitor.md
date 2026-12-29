# 02 - 7×24 快讯采集入库与突发重磅电报推送 Agent (`telegraph_monitor`)

## 1. 设计目标与解决的核心痛点

在停掉高内存占用的 Dify 与 RSSHub 容器后，本 Agent 直接基于 `AKShare` 免限流实时财经流构建了一套 **「统一新闻入库底座 + 7×24 突发重磅投研监控」** 系统，重点解决三个工程痛点：

1. **防重复轰炸**：同一重磅政策往往先由财联社首发，1~3 分钟内同花顺、富途等平台改写标题跟发。系统通过 **数据库 SHA1 指纹精确防重** + **字符 Bigram Jaccard 跨平台语义近似防重** 双重拦截。
2. **极省大模型 Token**：每 5 分钟轮询一次，全天约 800+ 条原始快讯 **100% 落盘存入 `SQLite`**，但先经本地规则漏斗砍掉 85% 盘口流水账（如涨跌异动、常规等利率逆回购），仅将高潜政策/产业催化合并为单次 JSON Batch 送审大模型，日均 API 成本不足 `0.05 元`。
3. **投研级板块推演与夜间免打扰**：大模型按严苛标准定级（`S / A / B / NOISE`），推演出 **受影响的 A 股细分概念板块与一句话传导逻辑**；仅 `S/A` 级触发飞书红/橙色卡片推送，且在 **`23:30 ~ 07:30`** 自动开启夜间完全静默（只入库归档、不响铃打扰）。

---

## 2. 三级漏斗数据流架构

```mermaid
flowchart TD
    A["定时调度器 (*/5 * * * *)"] --> B["三源并发采集 (collector.py)<br/>财联社电报 + 同花顺快讯 + 富途全球快讯"]
    B --> C["第 1 层：SQLite WAL 仓储 (news_db.py)<br/>SHA1 唯一指纹去重，100% 原始快讯持久化落盘"]
    C --> D{"第 2 层：本地零 Token 初筛 (filter.py)<br/>黑名单剔除噪音 + 白名单信号词 + 跨源近似查重"}
    D -- "拦截 85% 流水账/重复项" --> E["标记 RULE_SKIPPED 归档备查"]
    D -- "放行高潜快讯" --> F["第 3 层：DeepSeek 批量 JSON 定级 (prompts.py)<br/>评级 S/A/B/NOISE + 多空情绪 + 映射A股板块 + 传导逻辑"]
    F --> G["结构化投研标签回写 SQLite (LLM_SCORED)"]
    G --> H{"是否命中 S / A 级？"}
    H -- "B / NOISE" --> I["静默归档（供早报与行业分析 Agent 检索）"]
    H -- "S / A 级重磅" --> J{"是否处于 23:30~07:30 夜间静默期？"}
    J -- "是" --> K["夜间静默：仅入库不推飞书"]
    J -- "否" --> L["飞书彩色交互卡片秒推<br/>S级红卡 / A级橙卡 + 标记 is_pushed=1"]
```

---

## 3. 核心模块职责划分

| 模块路径 | 核心职责 |
| :--- | :--- |
| `core/storage/news_db.py` | `SQLite3 (WAL 模式)` 共享新闻仓储层，封装幂等批量写入、待评队列拉取、LLM 标签回写与按时间/等级检索接口。 |
| `core/notify/feishu.py` | 新增 `send_card()` 彩色标题交互式 Markdown 卡片推送，同时兼容飞书自建应用与群自定义机器人 Webhook。 |
| `agents/telegraph_monitor/collector.py` | 四源全部原生直连增强（保留 AKShare 自动兜底）：并发采集财联社（`level A/B`）、华尔街见闻（`score>=2`）、同花顺（`color=2/import>=2` + 完整长摘要）、富途（`level>=1`），100% 携带官方原文链接与编辑标红重点标记。 |
| `agents/telegraph_monitor/filter.py` | 零 Token 本地黑/白名单初筛与字符二元组（2-gram）跨平台近似重复检测。 |
| `agents/telegraph_monitor/prompts.py` | 首席事件驱动投研总监 Batch JSON 提示词与容错解析器。 |
| `agents/telegraph_monitor/agent.py` | 串联四步流水线，完整支持 `--collect-only`、`--dry-run` 与夜间静默窗口。 |

---

## 4. 本地调试与 Docker 部署命令

### 本地三步渐进式验证

```powershell
# 1. 查看已注册的 Agent 列表
.\.venv\Scripts\python.exe main.py list

# 2. 仅测试三源快讯采集、SQLite 去重入库与本地规则漏斗（不消耗 LLM Token，不推飞书）
.\.venv\Scripts\python.exe main.py run telegraph_monitor --collect-only

# 3. 完整跑通采集 + SQLite 入库 + DeepSeek 投研定级与板块推演（控制台打印卡片预览，不发飞书）
.\.venv\Scripts\python.exe main.py run telegraph_monitor --dry-run

# 4. 正式运行（若存在 S/A 级重磅且不在 23:30~07:30 静默期，直接推送飞书彩色卡片）
.\.venv\Scripts\python.exe main.py run telegraph_monitor
```

### 服务器 Docker 一键常驻运行

停掉 Dify 后，服务器直接启动单容器即可 7×24 自动托管（数据自动持久化在宿主机 `./data/news.db`）：

```bash
docker compose up -d --build
docker logs -f agents-runner
```

---

## 5. 40G 小硬盘零运维防爆保护机制

1. **数据库分级 TTL 自动瘦身**（每日凌晨 `03:00~03:09` 自动触发 `cleanup_expired_flashes()` 并截断 `.db-wal`）：
   * **盘口噪音（`RULE_SKIPPED` / `NOISE`）**：保留 **30 天** 后自动清理，腾出的数据页自动复用于后续新快讯；
   * **一般资讯（`B` 级）**：保留 **365 天**；
   * **重磅催化精华（`S` / `A` 级及已推送记录）**：**永久保留**（数据库总体积长期恒定在 `50MB ~ 150MB` 以内）。
2. **Docker 容器日志封顶**：`docker-compose.yml` 已配置 `json-file` 日志轮转（`20m × 3 = 60MB` 封顶），彻底杜绝容器日志占满系统盘。
