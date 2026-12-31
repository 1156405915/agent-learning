"""
大模型统一调用客户端（支持旗舰深研主模型 DeepSeek 与高频免费门卫小模型 Qwen/Qwen3.5-4B 双槽位路由）。
职责：封装 OpenAI 兼容接口，统一处理超时重试、Qwen3/3.5 思考模式开关与 `<think>` 标签清洗。
"""

from __future__ import annotations

import re
import time
import requests

from core.config import Settings, get_logger

logger = get_logger("core.llm")

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.IGNORECASE)


class LLMClient:
    """
    轻量级 OpenAI Chat Completions 兼容客户端。
    默认使用 `LLM_*`（DeepSeek 深研槽位）；传入 `use_fast=True` 时自动切换至 `FAST_LLM_*`（如硅基流动免费 `Qwen/Qwen3.5-4B`）。
    """

    def __init__(self, settings: Settings, *, use_fast: bool = False) -> None:
        if use_fast:
            self.api_key = settings.fast_llm_api_key
            self.base_url = settings.fast_llm_base_url
            self.default_model = settings.fast_llm_model
        else:
            self.api_key = settings.llm_api_key
            self.base_url = settings.llm_base_url
            self.default_model = settings.llm_model

    def is_configured(self) -> bool:
        """判断当前槽位是否已配置有效 API Key。"""
        return bool(
            self.api_key
            and not self.api_key.startswith(("sk-在这里", "pk-在这里"))
            and self.base_url
            and self.default_model
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.7,
        enable_thinking: bool | None = None,
        timeout: int = 120,
        max_retries: int = 2,
    ) -> str:
        """
        发送对话补全请求并返回去除 `<think>` 思考过程后的纯净正文。
        针对 Qwen3 / Qwen3.5 系列结构化分类任务，可传 `enable_thinking=False` 显著降低延迟并提升 JSON 稳定性。
        """
        if not self.is_configured():
            raise ValueError("未配置有效的大模型 API_KEY，请在 .env 文件中设置后再运行。")

        target_model = model or self.default_model
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict = {
            "model": target_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Qwen3/Qwen3.5 在硅基流动默认开启 Thinking，高频结构化初筛时显式关闭可提速 4 倍以上
        if enable_thinking is not None and "qwen3" in target_model.lower():
            payload["enable_thinking"] = enable_thinking

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            start_ts = time.monotonic()
            try:
                resp = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                # 兼容部分网关不支持 enable_thinking 字段返回 400 的情况，自动剥离该字段无缝重试
                if resp.status_code == 400 and "enable_thinking" in payload:
                    payload.pop("enable_thinking", None)
                    continue

                if resp.status_code in (429, 500, 502, 503, 504) and attempt <= max_retries:
                    logger.warning(
                        "LLM 接口返回状态码 %s（model=%s, 第 %s 次尝试），等待后重试...",
                        resp.status_code,
                        target_model,
                        attempt,
                    )
                    time.sleep(2 * attempt)
                    continue

                resp.raise_for_status()
                data = resp.json()
                elapsed = time.monotonic() - start_ts
                usage = data.get("usage") or {}
                logger.info(
                    "LLM 调用完成 | model=%s | elapsed=%.1fs | prompt_tokens=%s | completion_tokens=%s",
                    target_model,
                    elapsed,
                    usage.get("prompt_tokens", "-"),
                    usage.get("completion_tokens", "-"),
                )
                raw_content = data["choices"][0]["message"].get("content") or ""
                return _THINK_BLOCK_RE.sub("", raw_content).strip()
            except (requests.RequestException, KeyError, IndexError) as exc:
                last_exc = exc
                if attempt <= max_retries:
                    logger.warning("LLM 请求异常（model=%s, 第 %s 次尝试）: %s，即将重试...", target_model, attempt, exc)
                    time.sleep(2 * attempt)

        raise RuntimeError(f"LLM 调用失败（model={target_model}, 已重试 {max_retries} 次）: {last_exc}") from last_exc

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        timeout: int = 120,
        max_retries: int = 2,
    ) -> dict:
        """
        支持多轮消息历史与 OpenAI 原生 Function Calling (`tools`) 的智能体对话接口。

        输出：
          标准化的 assistant 消息字典：`{"role": "assistant", "content": str, "tool_calls": list[dict]}`。
          当 `tool_calls` 非空时，调用方执行对应工具并将 `role="tool"` 结果追加回 `messages` 进入下一轮推理。
        """
        if not self.is_configured():
            raise ValueError("未配置有效的大模型 LLM_API_KEY，请在 .env 文件中设置后再运行。")

        target_model = model or self.default_model
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict = {
            "model": target_model,
            "temperature": temperature,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            start_ts = time.monotonic()
            try:
                resp = requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt <= max_retries:
                    logger.warning(
                        "Agent LLM 接口返回 %s（model=%s, 第 %s 次尝试），等待后重试...",
                        resp.status_code,
                        target_model,
                        attempt,
                    )
                    time.sleep(2 * attempt)
                    continue

                resp.raise_for_status()
                data = resp.json()
                elapsed = time.monotonic() - start_ts
                usage = data.get("usage") or {}
                msg = data["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []
                logger.info(
                    "Agent LLM 推理完成 | model=%s | elapsed=%.1fs | tool_calls=%s | prompt_tokens=%s | completion_tokens=%s",
                    target_model,
                    elapsed,
                    len(tool_calls),
                    usage.get("prompt_tokens", "-"),
                    usage.get("completion_tokens", "-"),
                )
                raw_content = msg.get("content") or ""
                clean_content = _THINK_BLOCK_RE.sub("", raw_content).strip()
                out_msg: dict = {
                    "role": "assistant",
                    "content": clean_content,
                }
                if tool_calls:
                    out_msg["tool_calls"] = tool_calls
                return out_msg
            except (requests.RequestException, KeyError, IndexError) as exc:
                last_exc = exc
                if attempt <= max_retries:
                    logger.warning("Agent LLM 请求异常（第 %s 次尝试）: %s，即将重试...", attempt, exc)
                    time.sleep(2 * attempt)

        raise RuntimeError(f"Agent LLM 调用失败（model={target_model}, 已重试 {max_retries} 次）: {last_exc}") from last_exc
