"""
飞书长连接（WebSocket）纯传输网关模块（与具体投研/量化业务逻辑彻底解耦）。
职责：
  1. 基于飞书官方 `lark-oapi` 长连接实时接收私聊与群聊 `@机器人` 消息，无需公网域名或内网穿透；
  2. 内置 `message_id` 幂等防重与后台异步工作线程池，确保 1 毫秒内向飞书返回 ACK，杜绝长耗时任务触发飞书重推；
  3. 单例持有 `NewsRepository`、`FeishuNotifier` 与 `InvestmentAssistantAgent`，避免每条消息重复触发建表 DDL，
     将清洗后的用户输入统一转交 `agents.assistant` 主脑进行 Tool-Calling 调度并将结果卡片原路推回飞书。
"""

from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import re
import threading

from agents.assistant import InvestmentAssistantAgent
from core.config import Settings, get_logger
from core.notify.feishu import FeishuNotifier
from core.storage.news_db import NewsRepository

logger = get_logger("core.bot.feishu_ws")

# 清理群聊中飞书自动注入的 @_user_1 等提及占位符
_AT_MENTION_RE = re.compile(r"@_user_\d+\s*|@_all\s*")


class FeishuBotServer:
    """
    飞书长连接双向消息网关。
    支持独立前台启动（`python main.py bot`），也支持在 `python main.py serve` 中作为后台守护线程与定时任务同进程共生。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.notifier = FeishuNotifier(self.settings)
        self.repo = NewsRepository(self.settings.news_db_path)
        self.agent = InvestmentAssistantAgent(self.settings, self.repo)
        self._seen_ids: deque[str] = deque(maxlen=500)
        self._lock = threading.Lock()
        self._worker_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="feishu-agent")

    def is_configured(self) -> bool:
        """检查是否已配置真实可用的飞书自建应用凭证。"""
        app_id = self.settings.feishu_app_id
        app_secret = self.settings.feishu_app_secret
        return bool(app_id and app_secret and not app_id.startswith("cli_在这里"))

    def _safe_dispatch(self, user_text: str, chat_id: str) -> None:
        """后台工作线程执行器：将用户消息交给 `InvestmentAssistantAgent` 调度工具并推回交互卡片。"""
        clean_text = _AT_MENTION_RE.sub("", user_text or "").strip()
        try:
            def _on_progress(tip_msg: str) -> None:
                self.notifier.send_text(
                    tip_msg,
                    receive_id=chat_id,
                    receive_id_type="chat_id",
                )

            reply = self.agent.handle_message(
                clean_text,
                session_id=chat_id,
                progress_callback=_on_progress,
            )
            self.notifier.send_card(
                reply.card_title,
                reply.markdown_body,
                header_template=reply.header_color,
                receive_id=chat_id,
                receive_id_type="chat_id",
            )
        except Exception as exc:
            logger.exception("飞书 Agent 消息处理异常 | chat_id=%s | text=%s", chat_id, clean_text)
            try:
                self.notifier.send_text(
                    f"⚠️ Agent 执行遇到异常：{exc}",
                    receive_id=chat_id,
                    receive_id_type="chat_id",
                )
            except Exception:
                pass

    def start_blocking(self) -> None:
        """在当前线程阻塞启动飞书 WebSocket 长连接客户端（自动绑定独立 asyncio 事件循环）。"""
        import lark_oapi as lark
        from lark_oapi.api.im.v1 import P2ImMessageReceiveV1
        import lark_oapi.ws.client as lark_ws_client

        if not self.is_configured():
            raise ValueError("未配置有效的 FEISHU_APP_ID / FEISHU_APP_SECRET，无法启动飞书长连接机器人。")

        thread_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(thread_loop)
        lark_ws_client.loop = thread_loop

        def _on_message(data: P2ImMessageReceiveV1) -> None:
            if not data or not data.event or not data.event.message:
                return
            sender = data.event.sender
            if sender and sender.sender_type and sender.sender_type != "user":
                return

            msg = data.event.message
            msg_id = str(msg.message_id or "")
            if msg_id:
                with self._lock:
                    if msg_id in self._seen_ids:
                        return
                    self._seen_ids.append(msg_id)

            chat_id = str(msg.chat_id or "")
            msg_type = str(msg.message_type or "")
            if msg_type != "text":
                self._worker_pool.submit(
                    self.notifier.send_text,
                    "💡 目前仅支持文本输入，直接发股票代码/简称（如 301536、通信ETF）或任意投研指令即可。",
                    receive_id=chat_id,
                    receive_id_type="chat_id",
                )
                return

            try:
                content_obj = json.loads(msg.content or "{}")
                user_text = str(content_obj.get("text") or "").strip()
            except json.JSONDecodeError:
                user_text = ""

            logger.info("📩 收到飞书消息 | chat_id=%s | text=%s", chat_id, user_text)
            self._worker_pool.submit(self._safe_dispatch, user_text, chat_id)

        event_handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(_on_message)
            .build()
        )
        ws_client = lark.ws.Client(
            self.settings.feishu_app_id,
            self.settings.feishu_app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.INFO,
        )
        logger.info("🚀 飞书长连接网关已就绪（DeepSeek Tool-Calling 主脑已挂载）...")
        ws_client.start()

    def start_in_daemon_thread(self) -> threading.Thread | None:
        """在后台守护线程中静默拉起飞书长连接，供 `main.py serve` 与定时调度器同进程运行。"""
        if not self.settings.enable_feishu_bot:
            logger.info("ENABLE_FEISHU_BOT=false，已跳过启动飞书双向长连接机器人。")
            return None
        if not self.is_configured():
            logger.warning("尚未配置 FEISHU_APP_ID / FEISHU_APP_SECRET，飞书双向网关未启用。")
            return None

        t = threading.Thread(target=self.start_blocking, name="feishu-ws-daemon", daemon=True)
        t.start()
        return t
