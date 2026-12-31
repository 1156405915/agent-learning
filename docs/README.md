# Agent Learning 个人投研 Agent 与量化实战知识库

本项目沉淀了一套专为 **`4G 内存 + 40G 硬盘` 轻量云服务器** 打造的 **「7×24 财经情报采集 + AI 语义向量混合检索（Hybrid RAG）+ 飞书双向指令中心 + A 股量化实战工具箱」** 一体化生产系统。

演进路线遵循：**「低代码原型验证（停掉重内存 Dify/RSSHub） ➔ Python 纯原生高内聚重构 ➔ SQLite WAL + `BAAI/bge-m3` 向量混合知识库 ➔ Docker 单容器多任务常驻托管」**。

---

## 全景模块地图

| 分类 | 文档入口 | 核心能力与技术亮点 |
|---|---|---|
| **架构总览** | [v2.0 单容器投研与 Hybrid RAG 架构](architecture.md) | 单容器双线程共生（`APScheduler` + `Feishu WS`）、`SQLite float16` 向量存储、`NumPy` 流式余弦检索 + `FTS5` 加权 RRF 融合、40G 磁盘分级 TTL 防爆 |
| **Agent 01** | [每日新闻简报 Agent](agents/01-daily-news.md) | 早期 RSSHub 多源并发采集、三栏去重与防幻觉简报生成（可按需启停） |
| **Agent 02** | [7×24 快讯入库与突发重磅推送](agents/02-telegraph-monitor.md) | 财联社/华尔街见闻/同花顺/富途 **四源原生直连**（100% 原文链接 + `is_vip` 官方标红）、三级省 Token 漏斗、DeepSeek 板块推演、高优电报自动向量化、`23:30~07:30` 静默 |
| **Agent 03** | [飞书长连接双向网关配置](agents/03-feishu-bot.md) | 零公网域名/零穿透 `lark-oapi` WebSocket 纯传输网关（`<140` 行）、`message_id` 幂等防重与飞书开放平台配置清单 |
| **Agent 04** | [深度长文同步、90天回溯与纯向量检索](agents/04-depth-sync-fts5.md) | 东财券商行业研报（带 PDF）+ 第一财经深度 + 华尔街见闻长文（含👑**《追风交易台》/外资大行研报**永久珍藏）、90 天礼貌限速断点回溯、`BAAI/bge-m3` 纯向量检索 |
| **Agent 05** | [交互式投研与量化主脑深度拆解](agents/05-assistant-agent.md) | 自研 `agents/assistant` 纯原生 Function Calling 引擎：8 大原子工具箱、中文证券名反查、多工具多线程真并发、两级大 JSON 预算瘦身与多轮会话记忆全流程走读 |
| **量化工具箱** | [A 股量化回测与实盘辅助引擎](quant/01-quant-toolkit.md) | 策略⑥全 A 股 ~3,950 只年报+季报双重排雷小市值选股（5 年回测 `+341.99%`）、日内 `CDP+ATR+VWAP` 做 T 挂单测算与 1 分钟级零未来函数回放、六大策略 PK |
| **基础设施** | [RSSHub & SearXNG 内网隔离排障笔记](infra/rsshub-searxng.md) | Docker 自定义网络 DNS 机制、Dify `ssrf_proxy` 排障与服务解耦复盘 |
| **演进规划** | [待办与演进路线 (TODO)](todo.md) | 移动端 H5「历史重磅快讯墙」与飞书卡片双链接联动方案 |

---

## 快速开始与常用运维命令

### 1. 本地环境初始化

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# 在 .env 中填入 LLM_API_KEY (DeepSeek)、EMBEDDING_API_KEY (硅基流动免费 BAAI/bge-m3) 与飞书应用凭证
```

### 2. 核心调试与回填命令

```powershell
# 查看已注册的全部定时 Agent
python main.py list

# 手动运行一轮四源 7×24 快讯采集 + 大模型定级 + 自动向量化（试运行不推飞书）
python main.py run telegraph_monitor --dry-run

# 手动运行一轮三大深度信源（券商研报/一财/见闻追风交易台）增量同步与切片向量化
python main.py run depth_sync

# 一次性回溯最近 90 天历史深度研报与长文（带礼貌限速防封 IP + 双层断点续传）
python scripts/backfill_depth_history.py

# 一键将库内历史存量长文与高优快讯批量补齐 BAAI/bge-m3 语义向量
python scripts/backfill_embeddings.py

# 本地终端免登飞书直接与 DeepSeek 投研主脑对话（调试工具调度与多轮记忆）
python main.py chat "星宸科技今天怎么做T？"
python main.py chat

# 前台独立调试飞书长连接双向网关
python main.py bot
```

### 3. 服务器 Docker 常驻与代码热更新

```bash
# 首次构建并后台常驻运行（同时启动 APScheduler 定时采集 + 飞书长连接指令中心）
docker compose up -d --build

# 日常更新 Python 业务代码、提示词或 .env / schedules.yaml（挂载目录免重构建，3 秒生效）
git pull
docker compose restart

# 后台静默执行历史研报回溯或存量向量补齐
docker exec -d agents-runner python scripts/backfill_depth_history.py
docker exec -d agents-runner python scripts/backfill_embeddings.py

# 实时查看容器调度与飞书交互日志
docker logs --tail 100 -f agents-runner
```

### 4. 本地预览本 Docsify 架构文档站

```bash
python -m http.server 3000 -d docs
```

浏览器访问 `http://127.0.0.1:3000` 即可查看完整架构图与分模块实战指南。
