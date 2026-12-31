"""
轻量级线程安全会话短期记忆模块。
职责：按飞书 `chat_id`（或本地 CLI 会话标识）维护最近 N 轮对话上下文，支持代词指代与连续追问，超时自动释放内存。
"""

from __future__ import annotations

from collections import deque
import threading
import time


class SessionMemory:
    """
    基于内存环形队列的多会话短期记忆存储（零磁盘开销，30 分钟无交互自动过期回收）。
    """

    def __init__(
        self,
        *,
        max_turns: int = 6,
        ttl_seconds: int = 1800,
        max_answer_chars: int = 900,
    ) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self.max_answer_chars = max_answer_chars
        self._lock = threading.Lock()
        # chat_id -> (last_active_monotonic, deque[(user_text, assistant_text)])
        self._sessions: dict[str, tuple[float, deque[tuple[str, str]]]] = {}

    def get_history_messages(self, session_id: str) -> list[dict]:
        """读取指定会话尚未过期的历史消息列表（标准 OpenAI user/assistant 交替格式）。"""
        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                return []
            _, turns = entry
            msgs: list[dict] = []
            for u_txt, a_txt in turns:
                msgs.append({"role": "user", "content": u_txt})
                msgs.append({"role": "assistant", "content": a_txt})
            return msgs

    def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        """追加一轮完整问答记录，自动截断过长的历史卡片正文以节省上下文 Token。"""
        now = time.monotonic()
        compact_ans = assistant_text.strip()
        if len(compact_ans) > self.max_answer_chars:
            compact_ans = compact_ans[: self.max_answer_chars] + "...(历史回复已节选)"

        with self._lock:
            self._evict_expired_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                turns: deque[tuple[str, str]] = deque(maxlen=self.max_turns)
            else:
                _, turns = entry
            turns.append((user_text.strip(), compact_ans))
            self._sessions[session_id] = (now, turns)

    def clear(self, session_id: str) -> None:
        """清空指定会话的上下文记忆。"""
        with self._lock:
            self._sessions.pop(session_id, None)

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [
            sid
            for sid, (last_ts, _) in self._sessions.items()
            if now - last_ts > self.ttl_seconds
        ]
        for k in expired_keys:
            self._sessions.pop(k, None)
