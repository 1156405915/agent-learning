# 02 - 7×24 四源快讯纯净入库、向量前置去重与双模型分层推送 (`telegraph_monitor`)

## 1. 设计目标与 v2.1 向量前置极简架构

本 Agent 遵循 **「原始事实至上（Raw Data First）+ 向量前置（Vector-First）+ 大小模型分层把关」** 原则，重点解决四个实战痛点：

1. **四源原生直连（100% 纯净原文 + 原文链接 + 官方标红重点）**：并发覆盖 **财联社 (`cls`)、华尔街见闻 (`wscn`)、同花顺 (`ths`)、富途 (`futu`)**，底表只存 100% 零失真原文，移除冗余 FTS5 分词表。
2. **`BAAI/bge-m3` 向量前置跨平台/跨语言同事件去重**：剔除一句话盘口涨跌播报后，进门第一步批量生成 `1024` 维多语种语义向量并与近 8 小时向量库做余弦比对（`sim >= 0.84` 且内置 **股票代码 & 公告主体防误杀校验**）——无论是同花顺改写财联社，还是富途编译外媒英文快讯，同一事件当场折叠拦截。
3. **`Qwen/Qwen3.5-4B` 免费门卫初筛 + `DeepSeek` 总监终审**：
   * **第一棒（硅基流动免费 `Qwen/Qwen3.5-4B`，自动复用硅基流动密钥）**：8 条小批次、关闭思考模式，将 90%+ 的普通 `B` 级与 `NOISE` 零成本过滤归档；
   * **第二棒（旗舰 `DeepSeek`）**：仅当门卫发现疑似 `S / A` 级重磅（每天仅寥寥数条）时才唤醒终审复核，既杜绝小模型虚标刷屏，又让日常运行成本近乎归零。
4. **持仓关联置顶提醒与夜间免打扰**：若 `S/A` 级重磅关联用户录入的持仓，卡片顶部自动标红提醒；`23:30 ~ 07:30` 自动静默归档不响铃。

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
