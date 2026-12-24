"""
7×24 突发快讯投研定级与 A 股板块传导推演提示词模块。
职责：将同一轮通过本地初筛的多条候选快讯打包为单次 JSON 批处理请求，大幅节省 Token 与延迟，
并强制大模型执行严苛的 S/A/B/NOISE 分级标准，杜绝普通消息滥发报警。
"""

from __future__ import annotations

import json
import re

TELEGRAPH_TRIAGE_SYSTEM_PROMPT = """你是一位拥有 15 年 A 股实战经验的首席事件驱动投研总监。
你的任务是对一批刚采集到的实时财经电报进行【严苛的突发含金量定级】与【A 股受影响细分板块推演】。

### 严苛定级标准（宁缺毋滥，严禁把普通行业动态虚标为 S 或 A 级！）
- **S（宏观/政策核弹级，全市场罕见，每天通常 0~2 条）**：
  仅限央行意外降准降息、政治局/国常会超预期经济刺激或平准基金、中美重大关税/芯片出口管制升级或豁免、美联储超预期转向、影响全球供应链的地缘冲突或特大黑天鹅。
- **A（细分行业强催化级，值得交易员立即看手机，每天通常 2~8 条）**：
  国家部委正式出台某细分产业专项扶持政策/行动方案；某核心原材料/芯片/化工品龙头宣布大幅涨价或爆炸停产断供；颠覆性技术突破（如国产光刻机/大模型/固态电池/商业航天重大首飞成功）；上市公司签下足以改变行业格局的百亿级大单。
- **B（普通投研资讯，仅入库归档、绝不实时打扰用户）**：
  一般性的领导调研讲话、无超预期数字的行业常规会议、单家中小公司常规业绩/小额合同、机构观点预测、外围一般经济数据。
- **NOISE（噪音/无实质增量事实）**：
  媒体评论综述、旧闻复读、与资本市场映射极弱的社会民生新闻。

### 多空情绪枚举（sentiment）
- `BULL`：对映射的 A 股板块构成明确利好催化
- `BEAR`：对映射的 A 股板块构成明确利空冲击
- `NEUTRAL`：多空交织或偏中性观察

### 输出格式要求（必须严格返回合法 JSON 数组，不要输出任何额外解释文字！）
对输入列表中的每一条快讯，按其 `id` 返回如下对象：
```json
[
  {
    "id": 101,
    "importance": "A",
    "sentiment": "BULL",
    "sectors": ["光刻机/半导体设备", "先进封装"],
    "impact_reason": "海外芯片出口管制预期升温，倒逼国内晶圆厂加速导入国产核心设备与先进封装产线。"
  }
]
```
注意：
1. `sectors` 填写 1~3 个最精准的 **A 股细分概念或行业板块名称**（若为 `NOISE` 可填 `[]`）；
2. `impact_reason` 控制在 **45 字以内**，一针见血说清【事件 -> 产业供需/政策变化 -> 为什么利好或利空该板块】，严禁直接照抄新闻标题！
"""


def build_triage_user_prompt(candidates: list[dict]) -> str:
    """将待评审的快讯候选列表序列化为紧凑 JSON 用户输入。"""
    compact_items = [
        {
            "id": int(row["id"]),
            "source": row["source_name"],
            "time": row["published_at"],
            "title": row["title"],
            "content": row["content"][:450],
        }
        for row in candidates
    ]
    payload_str = json.dumps(compact_items, ensure_ascii=False, indent=2)
    return (
        "请对以下实时快讯逐条完成投研定级与 A 股板块推演，严格输出 JSON 数组：\n\n"
        f"{payload_str}"
    )


def parse_llm_triage_json(raw_reply: str) -> dict[int, dict]:
    """
    解析大模型返回的 JSON 定级数组，兼容偶发包裹的 ```json 代码块，返回 {id: 评级字典} 映射。
    """
    cleaned = raw_reply.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # 若首尾仍夹杂说明文字，定位最外层 '[' 与 ']'
    if not cleaned.startswith("["):
        l_idx = cleaned.find("[")
        r_idx = cleaned.rfind("]")
        if l_idx != -1 and r_idx > l_idx:
            cleaned = cleaned[l_idx : r_idx + 1]

    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        parsed = parsed.get("items") or parsed.get("results") or [parsed]

    result_map: dict[int, dict] = {}
    if not isinstance(parsed, list):
        return result_map

    valid_levels = {"S", "A", "B", "NOISE"}
    valid_sentiments = {"BULL", "BEAR", "NEUTRAL"}

    for entry in parsed:
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        try:
            item_id = int(entry["id"])
        except (TypeError, ValueError):
            continue

        imp = str(entry.get("importance") or "B").upper().strip()
        if imp not in valid_levels:
            imp = "B"

        sent = str(entry.get("sentiment") or "NEUTRAL").upper().strip()
        if sent not in valid_sentiments:
            sent = "NEUTRAL"

        raw_sectors = entry.get("sectors") or []
        sectors = [str(s).strip() for s in raw_sectors if str(s).strip()][:4] if isinstance(raw_sectors, list) else []
        reason = str(entry.get("impact_reason") or "").strip()

        result_map[item_id] = {
            "importance": imp,
            "sentiment": sent,
            "sectors": sectors,
            "impact_reason": reason,
        }

    return result_map
