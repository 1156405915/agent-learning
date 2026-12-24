"""
7×24 多源实时财经快讯并发采集模块。
职责：并发拉取财联社电报（A股最快）、同花顺全球直播（宏观与异动解读）、富途全球快讯（隔夜美股与科技巨头映射），
统一清洗标题与时间戳格式，单源网络抖动不影响其余源正常入库。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import re
from typing import Callable

import akshare as ak
import pandas as pd

from core.config import get_logger
from core.storage.news_db import FlashNewsItem

logger = get_logger("agents.telegraph_monitor.collector")

_BRACKET_TITLE_RE = re.compile(r"^【([^】]{2,80})】")


def _extract_title(raw_title: str, content: str) -> str:
    """
    若原始快讯缺少独立标题，优先提取正文开头的【标题】，否则截取首句前 38 字作为摘要标题。
    """
    t = str(raw_title or "").strip()
    if t and t.lower() != "nan":
        return t

    c = str(content or "").strip()
    m = _BRACKET_TITLE_RE.match(c)
    if m:
        return m.group(1).strip()

    first_clause = re.split(r"[。！？；\n]", c, maxsplit=1)[0].strip()
    return first_clause[:38] + ("..." if len(first_clause) > 38 else "")


def _normalize_datetime(raw_dt: object, fallback_date: object = None) -> str:
    """将各平台不同格式的发布时间统一转换为 'YYYY-MM-DD HH:MM:SS' 字符串。"""
    now_dt = datetime.now()
    s = str(raw_dt or "").strip()
    d = str(fallback_date or "").strip()

    if d and d.lower() != "nan" and len(s) <= 8 and ":" in s:
        combined = f"{d} {s}"
    else:
        combined = s

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S", "%H:%M:%S", "%H:%M"):
        try:
            parsed = datetime.strptime(combined, fmt)
            if fmt.startswith("%H"):
                parsed = parsed.replace(year=now_dt.year, month=now_dt.month, day=now_dt.day)
            return parsed.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue

    try:
        ts = pd.to_datetime(combined)
        if not pd.isna(ts):
            return ts.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    return now_dt.strftime("%Y-%m-%d %H:%M:%S")


def _fetch_cls_telegraph() -> list[FlashNewsItem]:
    """拉取财联社 7×24 全球电报（A股题材、部委吹风与突发政策第一信源）。"""
    df = ak.stock_news_global_cls(symbol="全部")
    items: list[FlashNewsItem] = []
    if df is None or df.empty:
        return items

    for _, row in df.iterrows():
        content = str(row.get("内容") or "").strip()
        if not content or content.lower() == "nan":
            continue
        title = _extract_title(str(row.get("标题") or ""), content)
        pub_at = _normalize_datetime(row.get("发布时间"), row.get("发布日期"))
        items.append(
            FlashNewsItem(
                source="cls",
                source_name="财联社电报",
                title=title,
                content=content,
                url="",
                published_at=pub_at,
            )
        )
    return items


def _fetch_ths_global() -> list[FlashNewsItem]:
    """拉取同花顺 7×24 全球财经直播快讯（带原文链接，宏观与行业解读全面）。"""
    df = ak.stock_news_global_ths()
    items: list[FlashNewsItem] = []
    if df is None or df.empty:
        return items

    for _, row in df.iterrows():
        content = str(row.get("内容") or "").strip()
        if not content or content.lower() == "nan":
            continue
        title = _extract_title(str(row.get("标题") or ""), content)
        url = str(row.get("链接") or "").strip()
        if url.lower() == "nan":
            url = ""
        pub_at = _normalize_datetime(row.get("发布时间"))
        items.append(
            FlashNewsItem(
                source="ths",
                source_name="同花顺快讯",
                title=title,
                content=content,
                url=url,
                published_at=pub_at,
            )
        )
    return items


def _fetch_futu_global() -> list[FlashNewsItem]:
    """拉取富途牛牛 7×24 全球快讯（覆盖隔夜美股科技巨头、美联储与港股映射）。"""
    df = ak.stock_news_global_futu()
    items: list[FlashNewsItem] = []
    if df is None or df.empty:
        return items

    for _, row in df.iterrows():
        content = str(row.get("内容") or "").strip()
        if not content or content.lower() == "nan":
            continue
        title = _extract_title(str(row.get("标题") or ""), content)
        url = str(row.get("链接") or "").strip()
        if url.lower() == "nan":
            url = ""
        pub_at = _normalize_datetime(row.get("发布时间"))
        items.append(
            FlashNewsItem(
                source="futu",
                source_name="富途全球快讯",
                title=title,
                content=content,
                url=url,
                published_at=pub_at,
            )
        )
    return items


def collect_all_telegraphs() -> list[FlashNewsItem]:
    """
    并发采集三大核心 7×24 快讯源，按财联社 -> 同花顺 -> 富途优先级合并输出。
    财联社排在最前，确保跨平台发同一条重磅消息时优先命中 A 股最纯正的财联社电报版本。
    """
    providers: list[tuple[str, Callable[[], list[FlashNewsItem]]]] = [
        ("cls", _fetch_cls_telegraph),
        ("ths", _fetch_ths_global),
        ("futu", _fetch_futu_global),
    ]

    results_by_source: dict[str, list[FlashNewsItem]] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_map = {pool.submit(fn): key for key, fn in providers}
        for fut in as_completed(fut_map):
            src_key = fut_map[fut]
            try:
                fetched = fut.result()
                results_by_source[src_key] = fetched
                logger.info("快讯源 [%s] 拉取成功: %s 条", src_key, len(fetched))
            except Exception as exc:
                logger.warning("快讯源 [%s] 拉取异常（已隔离跳过）: %s", src_key, exc)
                results_by_source[src_key] = []

    merged: list[FlashNewsItem] = []
    for key, _ in providers:
        merged.extend(results_by_source.get(key, []))
    return merged
