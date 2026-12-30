"""
AI 语义向量（Embedding）统一客户端与文本切片工具模块。
职责：
  1. 封装 OpenAI 兼容 `/v1/embeddings` 接口（默认对接硅基流动免费的 `BAAI/bge-m3` 1024 维多语种长文本向量模型）；
  2. 自动完成批量分块请求（规避单次请求条数/Token 上限）、429/5xx 指数退避重试与 L2 单位向量归一化；
  3. 提供针对券商深度研报/长文的语义段落切片器，将上下文元信息（来源/行业/机构/标题）注入每个切片，提升跨段落召回精度。
"""

from __future__ import annotations

import time
import numpy as np
import requests

from core.config import Settings, get_logger

logger = get_logger("core.embedding")

# 单篇深度长文单切片最大字符数、相邻切片重叠字符数与单篇最大切片数（兼顾研报中后段细节召回与 40G 磁盘紧凑度）
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120
MAX_CHUNKS_PER_ARTICLE = 6
# 单条送入 Embedding 接口的安全字符上限（远低于 bge-m3 的 8192 Token 上限，避免极端超长文本报错）
MAX_EMBED_INPUT_CHARS = 2600


def normalize_vector_f16(vec: list[float] | np.ndarray) -> tuple[bytes, int]:
    """
    将原始浮点向量进行 L2 单位归一化后压缩为 float16 二进制字节流。

    设计原因（WHY）：
      L2 归一化后，两个向量的余弦相似度等价于直接求内积（dot product），NumPy 矩阵检索仅需几毫秒；
      存为 float16 可将 1024 维向量体积压缩至 2KB/条（3 万条仅约 58MB），且与 float32 余弦误差 < 0.0003。
    """
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    arr_f16 = arr.astype(np.float16)
    return arr_f16.tobytes(), int(arr_f16.shape[0])


def split_depth_article_chunks(
    *,
    source_name: str,
    category: str,
    author_or_org: str,
    title: str,
    content: str,
    is_trading_desk: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_chunks: int = MAX_CHUNKS_PER_ARTICLE,
) -> list[tuple[str, str]]:
    """
    将单篇深度研报或长文按自然段落切分为语义完整的文本块，并生成带元信息前缀的向量化输入文本。

    输出：
      列表项为 `(raw_chunk_text, embed_input_text)`：
      - `raw_chunk_text`：落盘保存的原始正文切片，命中后直接喂给回答大模型作为精准证据段；
      - `embed_input_text`：拼入了【来源/行业/机构/标题】的增强文本，用于计算语义向量，避免中后段切片丢失主语。
    """
    clean_body = (content or "").strip()
    if not clean_body:
        clean_body = title.strip()

    desk_label = "｜追风交易台·外资投行研报" if is_trading_desk else ""
    meta_parts = [p.strip() for p in (source_name, category, author_or_org) if p and p.strip()]
    header_prefix = f"【{'｜'.join(meta_parts)}{desk_label}】标题：{title.strip()}\n正文片段："

    paragraphs = [p.strip() for p in clean_body.splitlines() if p.strip()]
    if not paragraphs:
        paragraphs = [clean_body]

    raw_chunks: list[str] = []
    current_buf = ""

    for para in paragraphs:
        # 若单段本身超长，按固定步长带重叠切开
        if len(para) > chunk_size:
            if current_buf:
                raw_chunks.append(current_buf)
                current_buf = ""
            step = max(200, chunk_size - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    raw_chunks.append(piece)
                if len(raw_chunks) >= max_chunks:
                    break
        else:
            candidate = f"{current_buf}\n{para}".strip() if current_buf else para
            if len(candidate) <= chunk_size:
                current_buf = candidate
            else:
                if current_buf:
                    raw_chunks.append(current_buf)
                # 保留上一块末尾少量字符作为语义衔接重叠
                tail = current_buf[-overlap:] if (overlap > 0 and len(current_buf) > overlap) else ""
                current_buf = f"{tail}\n{para}".strip() if tail else para

        if len(raw_chunks) >= max_chunks:
            break

    if current_buf and len(raw_chunks) < max_chunks:
        raw_chunks.append(current_buf)

    if not raw_chunks:
        raw_chunks = [clean_body[:chunk_size]]

    result: list[tuple[str, str]] = []
    for chunk in raw_chunks[:max_chunks]:
        embed_input = f"{header_prefix}{chunk}"[:MAX_EMBED_INPUT_CHARS]
        result.append((chunk, embed_input))
    return result


def build_flash_embed_text(
    *,
    source_name: str,
    title: str,
    content: str,
    sectors_text: str = "",
    impact_reason: str = "",
) -> str:
    """
    拼接单条 7×24 财经电报的向量化输入文本。
    同时融合电报原文与大模型推演出的受影响板块/传导逻辑，使隐含产业链影响的快讯也能被语义搜出。
    """
    extra = ""
    if sectors_text or impact_reason:
        extra = f"\n受影响板块与传导逻辑：{sectors_text} {impact_reason}".strip()
    full = f"【{source_name}】{title.strip()}\n{content.strip()}{extra}"
    return full[:MAX_EMBED_INPUT_CHARS]


class EmbeddingClient:
    """
    轻量级 OpenAI Embeddings 兼容客户端（零额外依赖，默认对接硅基流动 `BAAI/bge-m3`）。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or Settings.from_env()
        self.api_key = cfg.embedding_api_key
        self.base_url = cfg.embedding_base_url
        self.model = cfg.embedding_model

    def is_configured(self) -> bool:
        """检查是否已配置真实可用的 Embedding API 密钥。"""
        return bool(
            self.api_key
            and not self.api_key.startswith("sk-在这里")
            and self.base_url
            and self.model
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 20,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> list[tuple[bytes, int]]:
        """
        批量将文本列表编码为 L2 归一化后的 `(float16_bytes, dim)` 向量列表，顺序与输入严格一一对应。

        边界与容错：
          硅基流动等平台对单次 `/embeddings` 请求的数组长度有限制（通常 <=32 条），
          因此默认按 20 条自动分批请求，并针对 429 限流或网关抖动做指数退避重试。
        """
        if not texts:
            return []
        if not self.is_configured():
            raise ValueError("未配置有效的 EMBEDDING_API_KEY，请在 .env 文件中设置后再调用向量化。")

        endpoint = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        all_results: list[tuple[bytes, int]] = []
        safe_batch = max(1, min(32, batch_size))

        for start in range(0, len(texts), safe_batch):
            sub_texts = [
                (t.strip()[:MAX_EMBED_INPUT_CHARS] if (t and t.strip()) else "空")
                for t in texts[start : start + safe_batch]
            ]
            payload = {
                "model": self.model,
                "input": sub_texts,
                "encoding_format": "float",
            }

            last_exc: Exception | None = None
            for attempt in range(1, max_retries + 2):
                try:
                    resp = requests.post(
                        endpoint,
                        headers=headers,
                        json=payload,
                        timeout=timeout,
                    )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt <= max_retries:
                        wait_s = min(20, 2 ** attempt)
                        logger.warning(
                            "Embedding 接口返回 %s（第 %s 次尝试），等待 %ss 后重试...",
                            resp.status_code,
                            attempt,
                            wait_s,
                        )
                        time.sleep(wait_s)
                        continue

                    resp.raise_for_status()
                    body = resp.json()
                    items = sorted(body["data"], key=lambda x: int(x["index"]))
                    if len(items) != len(sub_texts):
                        raise RuntimeError(
                            f"Embedding 返回条数不匹配：期望 {len(sub_texts)}，实际 {len(items)}"
                        )
                    for item in items:
                        all_results.append(normalize_vector_f16(item["embedding"]))
                    last_exc = None
                    break
                except (requests.RequestException, KeyError, ValueError, RuntimeError) as exc:
                    last_exc = exc
                    if attempt <= max_retries:
                        wait_s = min(20, 2 ** attempt)
                        logger.warning(
                            "Embedding 请求异常（第 %s 次尝试）: %s，等待 %ss 后重试...",
                            attempt,
                            exc,
                            wait_s,
                        )
                        time.sleep(wait_s)

            if last_exc is not None:
                raise RuntimeError(
                    f"Embedding 调用失败（model={self.model}, 已重试 {max_retries} 次）: {last_exc}"
                ) from last_exc

        return all_results

    def embed_query(self, query: str) -> np.ndarray:
        """
        将用户的单句飞书自然语言提问编码为 float32 单位查询向量，供 NumPy 矩阵直接计算余弦相似度。
        """
        vec_bytes, _ = self.embed_texts([query], batch_size=1)[0]
        arr = np.frombuffer(vec_bytes, dtype=np.float16).astype(np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr
