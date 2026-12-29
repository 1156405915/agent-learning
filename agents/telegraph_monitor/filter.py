"""
本地零 Token 快讯初筛与跨平台近似去重漏斗。
职责：
  1. 拦截多平台复读同一事件的近似重复电报（字符 Bigram Jaccard 相似度检测）；
  2. 秒杀盘中涨跌播报、常规逆回购、收评流水账等无投研价值的盘口噪音；
  3. 仅放行具备宏观政策、产业催化、技术突破、贸易摩擦或重大订单信号的高潜快讯进入大模型终审。
"""

from __future__ import annotations

import re

# 去除报头、日期和标点符号，提取纯语义文本用于计算跨平台相似度
_STRIP_HEADER_RE = re.compile(
    r"【[^】]{1,50}】|(?:财联社|同花顺|富途资讯|新浪财经|华尔街见闻)\d{0,2}月?\d{0,2}日?(?:电|讯)"
)
_PUNCT_SPACE_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]+")

# 盘口流水账与日常例行噪音特征词（命中且无特大政策词时直接本地拦截，不浪费大模型 Token）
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

# 高价值宏观政策、贸易摩擦、产业供需突变与核心科技赛道信号词库
HIGH_VALUE_KEYWORDS: tuple[str, ...] = (
    # 1. 宏观、央行、部委重磅政策与国际博弈
    "国务院", "国常会", "政治局", "央行", "人民银行", "降准", "降息", "LPR", "特别国债",
    "证监会", "发改委", "工信部", "财政部", "商务部", "科技部", "国资委", "金融监管总局",
    "美联储", "鲍威尔", "非农", "CPI", "关税", "出口管制", "制裁", "实体清单", "反制", "反倾销",
    "指导意见", "行动方案", "专项债", "平准基金", "印花税",
    # 2. 产业强烈供需与业绩催化信号
    "涨价", "上调报价", "提价", "停产", "减产", "爆炸", "事故", "断供", "缺货", "满产",
    "重大合同", "中标", "战略合作", "并购", "重组", "借壳", "突破", "首台", "首款", "量产",
    "获批", "临床", "翻倍", "暴增",
    # 3. A 股高弹性核心主线赛道
    "芯片", "半导体", "光刻", "先进封装", "HBM", "存储芯片", "算力", "智算中心", "液冷",
    "人工智能", "大模型", "AI", "智能体", "DeepSeek", "英伟达", "华为", "昇腾", "鸿蒙",
    "机器人", "具身智能", "低空经济", "飞行汽车", "商业航天", "卫星互联网", "量子",
    "固态电池", "自动驾驶", "无人驾驶", "脑机接口", "可控核聚变", "深海科技", "创新药",
)


def _to_char_bigrams(text: str) -> set[str]:
    """将文本清洗后切分为字符二元组集合（2-gram），无需重型分词依赖即可精准捕捉中文事件重合度。"""
    cleaned = _STRIP_HEADER_RE.sub("", text)
    cleaned = _PUNCT_SPACE_RE.sub("", cleaned).lower()
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def calc_bigram_similarity(text_a: str, text_b: str) -> float:
    """计算两段快讯文本的 Bigram Jaccard 相似度（0.0 ~ 1.0）。"""
    bg_a = _to_char_bigrams(text_a)
    bg_b = _to_char_bigrams(text_b)
    if not bg_a or not bg_b:
        return 0.0
    inter = len(bg_a & bg_b)
    union = len(bg_a | bg_b)
    return inter / union if union > 0 else 0.0


def is_near_duplicate(candidate_text: str, reference_texts: list[str], threshold: float = 0.50) -> bool:
    """
    判断当前快讯是否与近期已推送或同批次已入选的快讯报道同一件事。
    阈值设为 0.50：实测同一部委公告被财联社与同花顺分别改写摘要时，二元组重合度通常在 0.55~0.85 之间。
    """
    for ref in reference_texts:
        if calc_bigram_similarity(candidate_text, ref) >= threshold:
            return True
    return False


def evaluate_local_rule_filter(title: str, content: str, *, is_vip: bool = False) -> tuple[bool, str]:
    """
    对单条快讯执行零成本本地规则初筛。
    若该条电报已被财联社编辑标红(level A/B)或华尔街见闻标红(score>=2)，只要不属于盘中涨跌异动噪音，即直接保送大模型终审。
    返回:
      (是否放行送审大模型, 放行或拦截原因说明)
    """
    full_text = f"{title} {content}"

    # 常规公开市场小额逆回购且利率维持不变属于每日例行公事，直接拦截防干扰
    if "逆回购操作" in full_text and ("保持不变" in full_text or "与上期持平" in full_text):
        return False, "央行常规等利率逆回购例行播报"

    # 命中盘中涨跌异动、龙虎榜、互动易等流水账黑名单时直接拦截
    for noise_kw in NOISE_PATTERNS:
        if noise_kw in full_text:
            return False, f"命中盘口流水账过滤词:{noise_kw}"

    # 源平台编辑官方标红的重点快讯无条件放行，杜绝新概念词未入词库导致漏报
    if is_vip:
        return True, "官方编辑标红重点快讯直通"

    # 过短的一句话碎片资讯且不含核心政策词，通常无独立推演价值
    if len(content.strip()) < 22:
        return False, "正文过短碎片消息"

    # 命中核心宏观/产业催化/主线赛道关键词则放行送入大模型做深度定级与板块推演
    for hv_kw in HIGH_VALUE_KEYWORDS:
        if hv_kw.lower() in full_text.lower():
            return True, f"命中高价值信号词:{hv_kw}"

    return False, "未命中宏观政策或核心产业催化词库"


def filter_batch_for_llm(
    new_rows: list[dict],
    recent_high_texts: list[str],
    max_batch_llm: int = 15,
) -> tuple[list[dict], list[tuple[int, str]]]:
    """
    对本轮新入库的快讯执行【本地规则初筛 + 跨平台近似防重】。

    输入:
      new_rows: 本轮首次写入 SQLite 的快讯字典列表（含 id, title, content）
      recent_high_texts: 库中最近 4 小时已推送或已评为 S/A 级的文本列表
      max_batch_llm: 单轮最多送入大模型的候选上限（防止长期停机重启后瞬间积压过多请求）
    输出:
      (通过初筛待送审 LLM 的快讯列表, 被拦截的 (id, 原因) 列表)
    """
    passed: list[dict] = []
    skipped: list[tuple[int, str]] = []
    running_refs = list(recent_high_texts)

    for row in new_rows:
        item_id = int(row["id"])
        combined_txt = f"{row['title']} {row['content']}"
        is_vip_flag = bool(row.get("is_vip"))

        ok, reason = evaluate_local_rule_filter(row["title"], row["content"], is_vip=is_vip_flag)
        if not ok:
            skipped.append((item_id, reason))
            continue

        if is_near_duplicate(combined_txt, running_refs):
            skipped.append((item_id, "跨平台近似重复快讯（近期已有同事件报道）"))
            continue

        passed.append(row)
        running_refs.append(combined_txt)

    # 若单轮合格候选超出上限，保留最新发布的 max_batch_llm 条送审，其余归档备查
    if len(passed) > max_batch_llm:
        overflow = passed[max_batch_llm:]
        passed = passed[:max_batch_llm]
        for ov in overflow:
            skipped.append((int(ov["id"]), f"超出单轮送审上限({max_batch_llm})延后归档"))

    return passed, skipped
