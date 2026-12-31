"""
7×24 快讯极简盘口噪音过滤与【向量前置（Vector-First）】跨平台/跨语言同事件去重模块。

设计原则（Raw Data First & Vector-First）：
  1. 仅用极简确定性黑名单剔除毫无信息增量的“盘中涨跌播报/常规等利率逆回购”流水账，
     不再使用死板的白名单关键词阉割新闻（避免漏掉新兴题材与黑天鹅）；
  2. 通过初筛的原始快讯第一时间批量编码 `BAAI/bge-m3` 多语种语义向量，与近 8 小时向量库做余弦内积，
     精准折叠“不同平台换词改写 / 中英编译同一事件”的重复稿；
  3. 内置【股票代码 & 公告主体防误杀护栏】，防止“A公司净利增45%”与“B公司净利增48%”因句式高度雷同被误判为同一新闻；
  4. 若向量接口偶发超时不可用，自动无感退回本地字符 Bigram 字面查重，确保突发监控 0 单点故障。
"""

from __future__ import annotations

import re
import numpy as np

from core.config import get_logger
from core.embedding import EmbeddingClient, build_flash_embed_text
from core.storage.news_db import NewsRepository

logger = get_logger("agents.telegraph_monitor.filter")

_STRIP_HEADER_RE = re.compile(
    r"【[^】]{1,50}】|(?:财联社|同花顺|富途资讯|新浪财经|华尔街见闻)\d{0,2}月?\d{0,2}日?(?:电|讯)[，,：:\s]*"
)
_PUNCT_SPACE_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]+")
# 匹配明确 6 位 A 股证券代码
_STOCK_CODE_RE = re.compile(r"(?<!\d)(?:00\d{4}|30\d{4}|60\d{4}|68\d{4})(?!\d)")
# 匹配典型个股公告前缀主体（如“星宸科技：...”、“【天赐材料：...”），排除常见部委/媒体通用词
_COMPANY_SUBJECT_RE = re.compile(r"^(?:【)?([\u4e00-\u9fa5A-Za-z]{2,8})(?:】)?[：:]")
_GENERIC_SPEAKERS: set[str] = {
    "财联社", "同花顺", "华尔街见闻", "富途资讯", "央行", "证监会", "商务部", "工信部", "发改委",
    "财政部", "外交部", "国务院", "美联储", "知情人士", "消息人士", "机构", "专家", "记者",
}

# 纯盘口价格流水账特征词（无基本面/事件增量，直接静默拦截，不调向量也不调大模型）
NOISE_PATTERNS: tuple[str, ...] = (
    "盘中异动",
    "盘初冲高",
    "盘初走强",
    "盘初拉升",
    "盘初跳水",
    "表现活跃",
    "局部活跃",
    "股走强",
    "直线涨停",
    "直线拉升",
    "震荡拉升",
    "震荡走强",
    "震荡走高",
    "持续走强",
    "持续拉升",
    "快速拉升",
    "快速跳水",
    "双双涨停",
    "多股涨停",
    "竞价看龙头",
    "焦点股",
    "午间收盘",
    "早盘收盘",
    "今日收盘",
    "开盘播报",
    "成交额突破",
    "成交额超",
    "主力资金净流入",
    "主力资金净流出",
    "龙虎榜",
    "连板股",
    "涨停分析",
    "跌停分析",
    "融资净买入",
    "大宗交易成交",
    "股东户数",
    "解除质押",
    "补充质押",
    "投资者关系活动",
    "互动平台表示",
    "互动易",
)


def is_obvious_market_noise(title: str, content: str, *, is_vip: bool = False) -> tuple[bool, str]:
    """
    判断快讯是否属于纯盘口价格播报或每日例行噪音。
    返回 `(是否为噪音应跳过, 原因)`。
    """
    full_text = f"{title} {content}"

    if "逆回购操作" in full_text and ("保持不变" in full_text or "与上期持平" in full_text):
        return True, "央行常规等利率逆回购例行播报"

    for noise_kw in NOISE_PATTERNS:
        if noise_kw in full_text:
            return True, f"命中盘口流水账过滤词:{noise_kw}"

    if not is_vip and len(content.strip()) < 18:
        return True, "正文过短碎片消息"

    return False, ""


def extract_subject_signatures(title: str, content: str) -> tuple[set[str], str]:
    """
    提取快讯中明确出现的 6 位股票代码集合与句首公司公告主体名，用于高向量相似度下的防误杀校验。
    """
    full = f"{title} {content}"
    codes = set(_STOCK_CODE_RE.findall(full))

    clean_head = _STRIP_HEADER_RE.sub("", title.strip() or content.strip()).strip()
    subj = ""
    m = _COMPANY_SUBJECT_RE.match(clean_head)
    if m:
        cand = m.group(1).strip()
        if cand not in _GENERIC_SPEAKERS:
            subj = cand
    return codes, subj


def has_conflicting_subject(
    title_a: str,
    content_a: str,
    title_b: str,
    content_b: str,
) -> bool:
    """
    判断两条语义句式高度相似的快讯是否其实在讲【两家不同的公司/股票代码】。
    例如：“星宸科技：前三季度净利增45%” vs “瑞芯微：前三季度净利增48%” -> 返回 True（主体冲突，绝不误判为重复）。
    """
    codes_a, subj_a = extract_subject_signatures(title_a, content_a)
    codes_b, subj_b = extract_subject_signatures(title_b, content_b)

    if codes_a and codes_b and codes_a.isdisjoint(codes_b):
        return True
    if subj_a and subj_b and subj_a != subj_b and (subj_a not in subj_b) and (subj_b not in subj_a):
        return True
    return False


def _to_char_bigrams(text: str) -> set[str]:
    """将文本切分为字符二元组集合（仅在向量 API 离线时作为降级防重兜底）。"""
    cleaned = _STRIP_HEADER_RE.sub("", text)
    cleaned = _PUNCT_SPACE_RE.sub("", cleaned).lower()
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def calc_bigram_similarity(text_a: str, text_b: str) -> float:
    """计算两段快讯文本的 Bigram Jaccard 字面相似度。"""
    bg_a = _to_char_bigrams(text_a)
    bg_b = _to_char_bigrams(text_b)
    if not bg_a or not bg_b:
        return 0.0
    inter = len(bg_a & bg_b)
    union = len(bg_a | bg_b)
    return inter / union if union > 0 else 0.0


def prepare_and_dedup_candidates(
    pending_rows: list[dict],
    repo: NewsRepository,
    embed_client: EmbeddingClient | None,
    *,
    sim_threshold: float = 0.84,
    lookback_hours: int = 8,
    max_batch_llm: int = 24,
) -> tuple[list[dict], list[tuple[int, str, bool]]]:
    """
    执行【极简盘口噪音剔除 ➔ BAAI/bge-m3 前置批量向量化 ➔ 跨平台/跨语言语义同事件去重】完整漏斗。

    输出：
      `(unique_candidates, skipped_records)`
      其中 `skipped_records` 每项为 `(item_id, skip_reason, drop_vector)`。
    """
    clean_rows: list[dict] = []
    skipped: list[tuple[int, str, bool]] = []

    # 按发布时间正序处理，确保同一事件中【最早首发】的电报被保留，后发跟风改写稿被折叠拦截
    ordered_rows = sorted(pending_rows, key=lambda r: (str(r.get("published_at") or ""), int(r["id"])))

    for row in ordered_rows:
        rid = int(row["id"])
        is_noise, reason = is_obvious_market_noise(
            row["title"],
            row["content"],
            is_vip=bool(row.get("is_vip")),
        )
        if is_noise:
            skipped.append((rid, reason, True))
        else:
            clean_rows.append(row)

    if not clean_rows:
        return [], skipped

    # 优先走【BAAI/bge-m3 向量前置】编码与余弦语义去重
    if embed_client is not None and embed_client.is_configured():
        try:
            embed_inputs = [
                build_flash_embed_text(
                    source_name=r["source_name"],
                    title=r["title"],
                    content=r["content"],
                )
                for r in clean_rows
            ]
            vec_results = embed_client.embed_texts(embed_inputs, batch_size=20)
            dim = vec_results[0][1]

            # 先读取过去 lookback_hours 小时已入库的参考向量（排除当前待处理批次自身）
            batch_id_set = {int(r["id"]) for r in clean_rows}
            hist_refs = repo.get_recent_flash_vectors(
                embed_client.model,
                dim,
                hours=lookback_hours,
                exclude_ids=batch_id_set,
            )

            ref_meta: list[dict] = list(hist_refs)
            ref_vecs: list[np.ndarray] = [
                np.frombuffer(h["embedding"], dtype=np.float16).astype(np.float32)
                for h in hist_refs
            ]

            accepted_rows: list[dict] = []
            vectors_to_save: list[tuple[int, bytes, int]] = []

            for row, (vec_bytes, v_dim) in zip(clean_rows, vec_results):
                rid = int(row["id"])
                cand_vec = np.frombuffer(vec_bytes, dtype=np.float16).astype(np.float32)

                is_dup = False
                dup_reason = ""
                if ref_vecs:
                    ref_mat = np.vstack(ref_vecs)
                    sims = ref_mat @ cand_vec
                    # 从相似度最高的参考新闻依次核对（若最高分主体冲突则看次高分）
                    hit_indices = np.flatnonzero(sims >= sim_threshold)
                    if len(hit_indices) > 0:
                        sorted_hits = sorted(hit_indices, key=lambda idx: float(sims[idx]), reverse=True)
                        for h_idx in sorted_hits:
                            ref_item = ref_meta[h_idx]
                            if not has_conflicting_subject(
                                row["title"],
                                row["content"],
                                ref_item["title"],
                                ref_item["content"],
                            ):
                                is_dup = True
                                dup_reason = (
                                    f"前置向量识别同事件改写重复(sim={float(sims[h_idx]):.2f}, "
                                    f"同#{ref_item['id']} {ref_item['source_name']})"
                                )
                                break

                if is_dup:
                    skipped.append((rid, dup_reason, True))
                else:
                    accepted_rows.append(row)
                    vectors_to_save.append((rid, vec_bytes, v_dim))
                    ref_meta.append(row)
                    ref_vecs.append(cand_vec)

            # 仅将确认为唯一首发事件的纯净原文向量持久化入库
            if vectors_to_save:
                repo.save_flash_vectors_batch(embed_client.model, vectors_to_save)

            if len(accepted_rows) > max_batch_llm:
                # 若单轮积压过多，保留最新的 max_batch_llm 条过筛（其余已存好向量，静默归档不丢数据）
                overflow = accepted_rows[:-max_batch_llm]
                accepted_rows = accepted_rows[-max_batch_llm:]
                for ov in overflow:
                    skipped.append((int(ov["id"]), f"超出单轮过筛上限({max_batch_llm})已前置存向量归档", False))

            return accepted_rows, skipped
        except Exception as exc:
            logger.warning("前置向量去重接口暂不可用，自动降级至本地字面查重兜底: %s", exc)

    # 降级兜底：未配向量密钥或远端短暂抖动时使用本地字符 Bigram 字面去重
    recent_texts = repo.get_recent_pushed_or_high_texts(hours=6)
    running_refs = list(recent_texts)
    fallback_accepted: list[dict] = []

    for row in clean_rows:
        rid = int(row["id"])
        combined = f"{row['title']} {row['content']}"
        if any(calc_bigram_similarity(combined, ref) >= 0.50 for ref in running_refs):
            skipped.append((rid, "跨平台字面近似重复快讯（降级查重）", True))
            continue
        fallback_accepted.append(row)
        running_refs.append(combined)

    if len(fallback_accepted) > max_batch_llm:
        overflow = fallback_accepted[:-max_batch_llm]
        fallback_accepted = fallback_accepted[-max_batch_llm:]
        for ov in overflow:
            skipped.append((int(ov["id"]), f"超出单轮过筛上限({max_batch_llm})归档", False))

    return fallback_accepted, skipped
