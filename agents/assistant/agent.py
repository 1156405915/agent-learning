"""
DeepSeek 投研与量化工具调度主脑 Agent 循环引擎（零硬编码正则，100% 原生 Function Calling）。
职责：
  1. 接收飞书或本地 CLI 的任意自然语言/证券代码输入，结合 `SessionMemory` 多轮对话记忆理解意图；
  2. 由满血 `DeepSeek (deepseek-chat)` 自主规划单步、多工具多线程并发（Parallel Execution）或多步串联调用（最多 4 轮）；
  3. 内置【工具输出体积预算控制与跨步自动瘦身】，防止长研报原文或全市场扫描大 JSON 在连续多步推理中撑爆上下文；
  4. 严格基于工具返回的实时盘口、量化选股结果与本地一手新闻/研报原文合成结构化投研卡片。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
import threading
import time
from typing import Any, Callable

from agents.assistant.memory import SessionMemory
from agents.assistant.tools import TOOL_SCHEMAS, AssistantToolkit
from core.config import Settings, get_logger
from core.llm import LLMClient
from core.storage.news_db import NewsRepository

logger = get_logger("agents.assistant.agent")

MAX_TOOL_STEPS = 4
# 当前轮次新鲜工具输出的最大字符预算（保留充沛的一手研报段落与选股细节供当前步直接推理）
MAX_FRESH_TOOL_CHARS = 5200
# 已被上一轮推理消费过的历史步工具输出折叠上限（保留股票代码/价格/标题/链接骨架，折叠已读长段落）
COMPACT_CONSUMED_TOOL_CHARS = 1100

ASSISTANT_SYSTEM_PROMPT = """你是主人的私人 A 股量化交易与事件驱动投研主脑 Agent（运行在飞书与终端）。
你身上挂载了实时行情做T、个人持仓管理、全市场小市值排雷选股、持续主线板块掘金以及本地一手深度研报/7×24电报语义向量检索工具。

### 核心行为准则（必须严格遵守）
1. **绝不凭空编造价格、持仓或新闻**：凡涉及具体股票/ETF现价、做T高低点、持仓盈亏、选股名单、近期研报或新闻事件，**必须先调用对应工具获取一手真实数据**。当问题同时涉及多个独立维度（如实时盘口做T + 近期研报/电报）时，**请在同一轮一次性并行发出多个 tool_calls**，系统会自动多线程并发执行。
2. **极简输入的默认习惯**：
   - 当用户仅发送一个证券代码或简称（如 `301536`、`515880`、`星宸科技`、`通信ETF`）时，直接调用 `get_intraday_t0_plan` 输出完整的 v2.0 实时盘口、分时黄线偏离、新闻联动、五档高抛低吸价格（保留工具返回的精确小数位，ETF 必须保留 3 位小数！）与机动股数；
   - 当用户说中文证券名时，原样将中文名传给工具的 `symbol_or_name`，由工具内部精确反查代码，切勿自行猜测冷门 6 位数字代码。
3. **忠实保留一手原文证据与链接**：
   - 引用 `search_raw_news_and_reports` 召回的券商深度研报或《追风交易台》长文时，务必引用原文中的具体数字/核心论据，并保留可点击的 `[网页原文](url)` 与 `[📄PDF研报](pdf_url)` Markdown 链接。
4. **干练的交易台排版风格**：
   - 使用清晰的粗体、列表与分隔线组织重点价格与结论，手机飞书一屏易读，不写空洞客套话。"""

# 长文本正文字段名集合：在预算超限时优先裁剪这些大段文本，100% 完整保留代码、价格、标题与 URL 链接字段
_LONG_TEXT_KEYS: set[str] = {"raw_excerpt", "raw_content", "content", "matched_chunk", "summary"}


def _shrink_json_structure(obj: Any, *, max_str_len: int, max_list_len: int) -> Any:
    """递归对 JSON 对象中的超长文本字段与长数组做结构化无损骨架裁剪，确保输出始终为合法 JSON。"""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str):
                # URL 链接与证券代码/标题等短标识不做激进截断，优先压缩大段原文正文
                cap = max_str_len if k in _LONG_TEXT_KEYS else max(max_str_len * 2, 260)
                if k in ("url", "pdf_url", "code", "name"):
                    out[k] = v
                elif len(v) > cap:
                    out[k] = v[:cap] + "...(已折叠)"
                else:
                    out[k] = v
            else:
                out[k] = _shrink_json_structure(v, max_str_len=max_str_len, max_list_len=max_list_len)
        return out
    if isinstance(obj, list):
        sliced = [
            _shrink_json_structure(item, max_str_len=max_str_len, max_list_len=max_list_len)
            for item in obj[:max_list_len]
        ]
        if len(obj) > max_list_len:
            sliced.append(f"...(其余 {len(obj) - max_list_len} 项已折叠)")
        return sliced
    return obj


def trim_tool_payload(raw_json: str, *, max_chars: int) -> str:
    """
    将单个工具返回的 JSON 字符串控制在 `max_chars` 预算以内：
      - 未超预算时 0 开销原样返回；
      - 超预算时按两档梯度做结构化字段折叠，保留完整代码、价格、链接与合法 JSON 语法。
    """
    if len(raw_json) <= max_chars:
        return raw_json

    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return raw_json[: max(120, max_chars - 20)] + "...(已截断)"

    # 梯度一：温和裁剪长段落；梯度二：紧缩为高密度骨架摘要（供跨步历史折叠使用）
    tiers = (
        [(520, 8), (260, 6), (120, 4)]
        if max_chars >= 3000
        else [(140, 5), (80, 3)]
    )
    candidate_str = raw_json
    for str_cap, list_cap in tiers:
        shrunk = _shrink_json_structure(parsed, max_str_len=str_cap, max_list_len=list_cap)
        candidate_str = json.dumps(shrunk, ensure_ascii=False)
        if len(candidate_str) <= max_chars:
            return candidate_str

    return json.dumps(
        {"_compacted_digest": candidate_str[: max(120, max_chars - 60)] + "...(已按预算折叠)"},
        ensure_ascii=False,
    )


def compact_consumed_tool_messages(
    messages: list[dict],
    *,
    max_chars: int = COMPACT_CONSUMED_TOOL_CHARS,
) -> int:
    """
    在进入新一轮工具调用前，对消息历史中【上一轮已被大模型读取消费过】的大体积 `role='tool'` 消息做原地折叠瘦身。
    返回本次成功释放的字符总数。
    """
    saved_chars = 0
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        old_content = str(msg.get("content") or "")
        if len(old_content) > max_chars:
            compacted = trim_tool_payload(old_content, max_chars=max_chars)
            diff = len(old_content) - len(compacted)
            if diff > 0:
                msg["content"] = compacted
                saved_chars += diff
    return saved_chars


@dataclass(frozen=True)
class AssistantReply:
    """Agent 完成推理后返回给消息网关（飞书卡片或 CLI 终端）的标准化响应对象。"""

    card_title: str
    header_color: str
    markdown_body: str
    tools_used: tuple[str, ...]


def _infer_card_style(tools_used: list[str]) -> tuple[str, str]:
    """根据本轮实际调用过的核心工具动态匹配飞书卡片标题与顶部主题色。"""
    if not tools_used:
        return "🤖 AI 投研与量化主脑", "blue"
    primary = tools_used[0]
    if len(set(tools_used)) >= 2:
        return "🧬 量化盘口 × 一手情报联动研判", "indigo"
    style_map = {
        "get_intraday_t0_plan": ("⚡ v2.0 日内做 T 与实时盘口", "red"),
        "get_portfolio_overview": ("💼 个人持仓实时体检 & 排雷", "indigo"),
        "manage_portfolio_holding": ("✅ 持仓记录已更新", "green"),
        "run_smallcap_screener": ("🌍 全 A 股双盈利排雷小市值选股", "purple"),
        "run_mainline_screener": ("🔥 A 股持续主线板块掘金雷达", "orange"),
        "search_raw_news_and_reports": ("📚 一手深度研报 & 电报原文检索", "wathet"),
        "get_recent_telegraphs": ("⚡ 近期 7×24 核心财经电报", "orange"),
        "get_knowledge_base_status": ("🧬 本地原文库 & AI 向量引擎状态", "indigo"),
    }
    return style_map.get(primary, ("🧠 AI 投研主脑回复", "wathet"))


class InvestmentAssistantAgent:
    """
    长生命周期的交互式投研主脑实例（持续复用数据库连接、会话记忆与并发工具执行线程池）。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        repo: NewsRepository | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.repo = repo or NewsRepository(self.settings.news_db_path)
        self.llm = LLMClient(self.settings, use_fast=False)
        self.toolkit = AssistantToolkit(self.settings, self.repo)
        self.memory = SessionMemory(max_turns=6, ttl_seconds=1800)
        self._tool_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="assistant-tool")

    @staticmethod
    def _parse_tool_call(tc: dict, step: int, idx: int) -> tuple[str, str, dict]:
        """提取单个 tool_call 的 ID、函数名与安全反序列化的参数字典。"""
        fn_info = tc.get("function") or {}
        t_name = str(fn_info.get("name") or "")
        raw_args = fn_info.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            parsed_args = {}
        call_id = str(tc.get("id") or f"call_{step}_{idx}_{t_name}")
        return call_id, t_name, parsed_args

    def _execute_tool_batch(
        self,
        step: int,
        tool_calls: list[dict],
        progress_callback: Callable[[str], None] | None,
    ) -> tuple[list[str], list[dict]]:
        """
        执行单轮推理产出的 1~N 个工具调用：
          - 单工具直接在当前线程零开销执行；
          - 多工具自动启用 `ThreadPoolExecutor` 多线程并发拉取，并严格按原 `tool_call_id` 顺序归并结果，
            同时确保同一轮并发最多只向飞书发送 1 条进度轻提示避免刷屏。
        """
        parsed_specs = [
            self._parse_tool_call(tc, step, idx)
            for idx, tc in enumerate(tool_calls)
        ]
        step_tool_names = [spec[1] for spec in parsed_specs]

        progress_lock = threading.Lock()
        progress_sent = {"done": False}

        def _once_progress(msg: str) -> None:
            if progress_callback is None:
                return
            with progress_lock:
                if not progress_sent["done"]:
                    progress_sent["done"] = True
                    progress_callback(msg)

        def _run_one(spec: tuple[str, str, dict]) -> dict:
            cid, t_name, t_args = spec
            raw_out = self.toolkit.execute(
                t_name,
                t_args,
                progress_callback=_once_progress,
            )
            trimmed_out = trim_tool_payload(raw_out, max_chars=MAX_FRESH_TOOL_CHARS)
            return {
                "role": "tool",
                "tool_call_id": cid,
                "content": trimmed_out,
            }

        start_ts = time.monotonic()
        if len(parsed_specs) == 1:
            cid, t_name, t_args = parsed_specs[0]
            logger.info("🛠️ Agent 单工具执行 [step=%s] | tool=%s | args=%s", step, t_name, t_args)
            tool_msgs = [_run_one(parsed_specs[0])]
        else:
            logger.info(
                "⚡ Agent 并行调度 %s 个工具 [step=%s] | tools=%s",
                len(parsed_specs),
                step,
                [(s[1], s[2]) for s in parsed_specs],
            )
            futures = [self._tool_pool.submit(_run_one, spec) for spec in parsed_specs]
            tool_msgs = [fut.result() for fut in futures]
            elapsed = time.monotonic() - start_ts
            logger.info(
                "⚡ 并行工具组执行完毕 [step=%s] | count=%s | wall_elapsed=%.2fs",
                step,
                len(parsed_specs),
                elapsed,
            )

        return step_tool_names, tool_msgs

    def handle_message(
        self,
        user_text: str,
        *,
        session_id: str = "default",
        progress_callback: Callable[[str], None] | None = None,
    ) -> AssistantReply:
        """
        处理用户的单轮输入，自动串联会话记忆、多工具并发调度、跨步上下文瘦身并生成最终卡片回复。
        """
        clean_text = (user_text or "").strip()
        if not clean_text:
            return AssistantReply(
                card_title="🤖 AI 投研与量化主脑",
                header_color="blue",
                markdown_body="直接发股票代码/中文名（如 `301536`、`通信ETF`）或自然语言指令（如 `看下我的持仓`、`选股`、`分析下主线板块`、`最近消费有什么研报`）即可调动全套量化与一手情报工具。",
                tools_used=(),
            )

        if clean_text in ("清空记忆", "重置对话", "reset"):
            self.memory.clear(session_id)
            return AssistantReply(
                card_title="🧹 会话上下文已重置",
                header_color="green",
                markdown_body="已清空当前窗口的短期对话记忆，我们可以开始全新的话题。",
                tools_used=(),
            )

        if not self.llm.is_configured():
            return AssistantReply(
                card_title="⚠️ 尚未配置 DeepSeek 主脑密钥",
                header_color="orange",
                markdown_body="请在 `.env` 中配置有效的 `LLM_API_KEY`（`deepseek-chat`）以启用飞书 Tool-Calling 智能体主脑。",
                tools_used=(),
            )

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")
        sys_prompt = f"{ASSISTANT_SYSTEM_PROMPT}\n\n当前系统时间：{now_str}"
        messages: list[dict] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self.memory.get_history_messages(session_id))
        messages.append({"role": "user", "content": clean_text})

        tools_used: list[str] = []
        final_answer = ""

        for step in range(1, MAX_TOOL_STEPS + 1):
            active_tools = TOOL_SCHEMAS if step < MAX_TOOL_STEPS else None
            assistant_msg = self.llm.chat_with_tools(
                messages,
                tools=active_tools,
                temperature=0.2,
            )
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                final_answer = assistant_msg.get("content") or "（未生成有效回复）"
                break

            # 进入第 2+ 步工具调用前，自动将前序已被模型消费过的大体积工具 JSON 折叠瘦身，释放上下文空间
            if step >= 2:
                saved = compact_consumed_tool_messages(messages)
                if saved > 0:
                    logger.info("🗜️ 跨步工具上下文自动瘦身完成 [step=%s] | 释放字符=%s", step, saved)

            messages.append(assistant_msg)
            step_names, step_tool_msgs = self._execute_tool_batch(
                step,
                tool_calls,
                progress_callback,
            )
            tools_used.extend(step_names)
            messages.extend(step_tool_msgs)

        if not final_answer:
            final_answer = "已完成工具执行，但模型未返回最终汇总文本，请换种方式重试。"

        self.memory.append_turn(session_id, clean_text, final_answer)

        title, color = _infer_card_style(tools_used)
        if tools_used:
            unique_tools = " ➔ ".join(dict.fromkeys(tools_used))
            footer = f"\n\n---\n*🛠️ Agent 已调度工具：`{unique_tools}`*"
        else:
            footer = ""

        return AssistantReply(
            card_title=title,
            header_color=color,
            markdown_body=final_answer + footer,
            tools_used=tuple(tools_used),
        )
