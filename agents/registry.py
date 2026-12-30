"""
多 Agent 注册中心。
职责：集中登记项目中所有可用 Agent 的元信息、默认定时策略与执行入口，
新增 Agent 时只需在此处注册一条 AgentSpec，CLI 与定时调度器即可自动识别。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from agents.daily_news.agent import run as run_daily_news
from agents.depth_sync.agent import run as run_depth_sync
from agents.telegraph_monitor.agent import run as run_telegraph_monitor
from core.config import Settings


@dataclass(frozen=True)
class AgentSpec:
    """单个 Agent 的标准化注册描述。"""

    name: str
    title: str
    description: str
    default_cron: str
    doc_path: str
    runner: Callable[..., str]


AGENT_REGISTRY: dict[str, AgentSpec] = {
    "daily_news": AgentSpec(
        name="daily_news",
        title="每日新闻简报 Agent",
        description="拉取 RSSHub 政策/财经/科技多源资讯，去重后经 DeepSeek 总结并推送到飞书群。",
        default_cron="0 8 * * *",
        doc_path="docs/agents/01-daily-news.md",
        runner=run_daily_news,
    ),
    "telegraph_monitor": AgentSpec(
        name="telegraph_monitor",
        title="7×24 突发重磅电报采集推送 Agent",
        description="并发拉取财联社/华尔街见闻/同花顺/富途快讯写入 SQLite+FTS5，经本地漏斗与 DeepSeek 定级后实时推 S/A 级飞书卡片。",
        default_cron="*/5 * * * *",
        doc_path="docs/agents/02-telegraph-monitor.md",
        runner=run_telegraph_monitor,
    ),
    "depth_sync": AgentSpec(
        name="depth_sync",
        title="深度长文与券商研报同步 Agent",
        description="每小时 0 Token 增量同步东财券商行业研报、第一财经深度与华尔街见闻长文至 SQLite+FTS5 全文索引库。",
        default_cron="0 * * * *",
        doc_path="docs/agents/04-depth-sync-fts5.md",
        runner=run_depth_sync,
    ),
}


def get_agent(name: str) -> AgentSpec:
    """
    按唯一标识获取已注册的 Agent；名称不存在时给出清晰的可用列表提示。
    """
    if name not in AGENT_REGISTRY:
        available = ", ".join(sorted(AGENT_REGISTRY.keys()))
        raise KeyError(f"未找到名为 '{name}' 的 Agent，当前可用: [{available}]")
    return AGENT_REGISTRY[name]


def execute_agent(
    name: str,
    settings: Settings | None = None,
    *,
    dry_run: bool = False,
    collect_only: bool = False,
) -> str:
    """
    统一调用指定 Agent 的入口函数。
    """
    spec = get_agent(name)
    return spec.runner(settings=settings, dry_run=dry_run, collect_only=collect_only)
