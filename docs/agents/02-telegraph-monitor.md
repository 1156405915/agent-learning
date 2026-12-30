# 02 - 7×24 四源快讯入库、板块推演与重磅电报推送 Agent (`telegraph_monitor`)

## 1. 设计目标与近期核心升级

在停掉高内存占用的 Dify 与 RSSHub 容器后，本 Agent 构建了一套 **「四源原生直连采集 + 三级省 Token 漏斗 + 产业链语义向量化 + 7×24 突发重磅监控」** 闭环，重点解决四个实战痛点：

1. **四源原生直连（100% 附带原文链接与官方标红重点）**：
   * 全面升级为原生 JSON 接口直连（保留 `AKShare` 自动降级兜底），并发覆盖 **财联社电报 (`cls`)、华尔街见闻 (`wscn`)、同花顺快讯 (`ths`)、富途全球快讯 (`futu`)** 四大一线信源；
   * 彻底解决早期 `AKShare` 财联社无详情链接导致长电报截断的问题（卡片正文上限放宽至 `1200` 字，98% 电报一屏完整展示，底部 100% 附官方原文直达链接）；
   * 自动提取各平台官方编辑室的标红加粗重点标记（财联社 `level A/B`、华尔街见闻 `score>=2`、同花顺 `color=2/import>=2`、富途 `level>=1` 统一映射为 `is_vip=1`），确保重要快讯绝不被本地初筛误杀。
2. **双重防重复轰炸**：同一重磅政策往往先由财联社首发，1~3 分钟内同花顺、富途改写标题跟发。系统通过 **数据库 SHA1 指纹同源去重** + **字符 Bigram Jaccard 跨平台语义近似防重** 双重拦截。
3. **极省大模型 Token**：每 5 分钟轮询一次，原始快讯 **100% 落盘存入 `SQLite`**，先经本地零成本规则漏斗砍掉约 85% 盘口异动流水账，仅将高潜政策/产业催化合并为单次 JSON Batch 送审 DeepSeek。
4. **产业链增强向量化与夜间免打扰**：大模型定级（`S / A / B / NOISE`）并推演出 **受影响 A 股细分板块与传导逻辑** 后，系统自动对非噪音电报（`S/A/B` 级）调用 **`BAAI/bge-m3`** 生成融合了【原文 + 映射板块 + 传导逻辑】的 `float16` 语义向量；仅 `S/A` 级触发飞书红/橙色卡片秒推，且在 **`23:30 ~ 07:30`** 自动开启夜间完全静默（照常采集定级与建向量，不响铃打扰）。

---

## 2. 四级流水线架构图

```mermaid
flowchart TD
    A["定时调度器 (*/5 * * * *)"] --> B["四源原生直连并发采集 (collector.py)<br/>财联社 + 华尔街见闻 + 同花顺 + 富途 (100% 原文URL + is_vip标红)"]
    B --> C["第 1 层：SQLite WAL 仓储 (news_db.py)<br/>SHA1 指纹去重，100% 原始快讯持久化 + FTS5 索引"]
    C --> D{"第 2 层：本地零 Token 初筛 (filter.py)<br/>黑名单剔除噪音 + is_vip/白名单直通 + Bigram 跨源查重"}
    D -- "拦截 ~85% 流水账/跨源重复" --> E["标记 RULE_SKIPPED 短期归档 (不生成向量)"]
    D -- "放行高潜快讯" --> F["第 3 层：DeepSeek 批量 JSON 定级 (prompts.py)<br/>评级 S/A/B/NOISE + 多空情绪 + 映射A股板块 + 传导逻辑"]
    F --> G["结构化投研标签回写 SQLite (LLM_SCORED)"]
    G --> V["第 4 层：高优电报自动向量化 (embedding.py)<br/>对 S/A/B 级融合【原文+板块+逻辑】生成 BAAI/bge-m3 float16 向量"]
    V --> H{"是否命中 S / A 级？"}
    H -- "B / NOISE" --> I["静默沉淀至向量知识库（供飞书语义问答随时检索）"]
    H -- "S / A 级重磅" --> J{"是否处于 23:30~07:30 夜间静默期？"}
    J -- "是" --> K["夜间静默：仅入库归档不推飞书"]
    J -- "否" --> L["飞书彩色交互卡片秒推 (1200字全文+原文链接)<br/>S级红卡 / A级橙卡 + 标记 is_pushed=1"]
```

---

## 3. 核心模块职责划分

| 模块路径 | 核心职责 |
| :--- | :--- |
| `agents/telegraph_monitor/collector.py` | 四源原生 JSON 并发采集（`AKShare` 自动兜底），提取完整正文、官方详情 URL 与 `is_vip` 编辑标红标记。 |
| `agents/telegraph_monitor/filter.py` | 零 Token 本地黑/白名单初筛、`is_vip` 保护与字符二元组（2-gram）跨平台近似重复检测。 |
| `agents/telegraph_monitor/prompts.py` | 事件驱动投研总监 Batch JSON 提示词与容错解析器。 |
| `core/embedding.py` | 将高价值快讯原文与大模型推演出的受影响板块/传导逻辑拼接后编码为 `BAAI/bge-m3` 1024 维 `float16` 单位向量。 |
| `core/storage/news_db.py` | `SQLite3 (WAL)` 仓储层，维护 `news_flashes`、`news_flash_vectors` 与 `news_flashes_fts` 及凌晨自动瘦身。 |
| `core/notify/feishu.py` | `send_card()` 彩色标题交互式 Markdown 卡片推送，同时兼容飞书自建应用与群 Webhook。 |
| `agents/telegraph_monitor/agent.py` | 串联采集、初筛、定级、增量向量化与静默/推送完整闭环。 |

---

## 4. 本地调试与线上运维命令

```powershell
# 1. 仅测试四源快讯采集、SQLite 去重入库与本地规则漏斗（0 Token，不推飞书）
.\.venv\Scripts\python.exe main.py run telegraph_monitor --collect-only

# 2. 完整跑通采集 + DeepSeek 定级推演 + BAAI/bge-m3 向量化（终端打印卡片预览，不推飞书）
.\.venv\Scripts\python.exe main.py run telegraph_monitor --dry-run

# 3. 正式运行一轮
.\.venv\Scripts\python.exe main.py run telegraph_monitor
```

---

## 5. 40G 小硬盘分级 TTL 自动瘦身机制

每日凌晨 `03:00~03:09` 自动触发 `cleanup_expired_flashes()`，同步清理主表、`news_flashes_fts` 与 `news_flash_vectors` 孤儿记录并执行 `PRAGMA wal_checkpoint(TRUNCATE)`：
* **盘口噪音（`RULE_SKIPPED` / `NOISE`）**：本身不生成向量，原文保留 **30 天** 后自动清理；
* **一般资讯（`B` 级）**：原文与语义向量保留 **365 天**；
* **重磅催化精华（`S` / `A` 级及所有已推送飞书记录）**：原文与语义向量 **永久保留**。
