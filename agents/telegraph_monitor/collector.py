"""
7×24 四大核心实时财经快讯并发采集模块。
职责：
  1. 财联社电报（原生 JSON 直连优先 + AKShare 兜底）：补齐被 AKShare 丢弃的官方原文详情页链接（https://www.cls.cn/detail/{id}）、
     官方红字加粗重点标记（level A/B），并自动剔除商业推广软文（is_ad=1）；
  2. 华尔街见闻全球快讯（官方公开 JSON 直连）：补齐高盛/大摩等外资投行最新研报、美联储与全球宏观汇率美债视角；
  3. 同花顺 7×24 全球财经直播：国内宏观、券商/期货晨报精摘与场内 ETF 异动关联；
  4. 富途牛牛 7×24 全球快讯：隔夜美股科技巨头（英伟达/特斯拉/苹果）与港股映射。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import hashlib
import re
import time
from typing import Callable
from urllib.parse import urlencode

import akshare as ak
import pandas as pd
import requests

from core.config import get_logger
from core.storage.news_db import FlashNewsItem

logger = get_logger("agents.telegraph_monitor.collector")

_BRACKET_TITLE_RE = re.compile(r"^【([^】]{2,80})】")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CN_TZ = timezone(timedelta(hours=8))
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def _extract_title(raw_title: str, content: str) -> str:
    """
    若原始快讯缺少独立标题，优先提取正文开头的【标题】，否则截取首句前 40 字作为摘要标题。
    """
    t = str(raw_title or "").strip()
    if t and t.lower() != "nan":
        return t

    c = str(content or "").strip()
    m = _BRACKET_TITLE_RE.match(c)
    if m:
        return m.group(1).strip()

    first_clause = re.split(r"[。！？；\n]", c, maxsplit=1)[0].strip()
    return first_clause[:40] + ("..." if len(first_clause) > 40 else "")


def _normalize_datetime(raw_dt: object, fallback_date: object = None) -> str:
    """将各平台不同格式的发布时间统一转换为北京时间 'YYYY-MM-DD HH:MM:SS' 字符串。"""
    now_dt = datetime.now(_CN_TZ)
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


def _unix_to_cn_str(ts_sec: object) -> str:
    """将秒级 Unix 时间戳转换为北京时间 'YYYY-MM-DD HH:MM:SS'。"""
    try:
        return datetime.fromtimestamp(int(float(ts_sec)), tz=_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return datetime.now(_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _fetch_cls_telegraph() -> list[FlashNewsItem]:
    """
    拉取财联社 7×24 全球电报。
    优先直连财联社官方 get_roll_list 接口（与 AKShare 同源，但额外保留官方详情页 URL、红字重点等级 level 与广告过滤）；
    若接口签名规则变动则自动无感降级回 AKShare 封装函数。
    """
    url = "https://www.cls.cn/v1/roll/get_roll_list"
    params = {
        "app": "CailianpressWeb",
        "category": "",
        "last_time": int(time.time()),
        "os": "web",
        "refresh_type": "1",
        "rn": "25",
        "sv": "8.4.6",
    }
    params["sign"] = hashlib.md5(
        hashlib.sha1(urlencode(params).encode("utf-8")).hexdigest().encode("utf-8")
    ).hexdigest()

    try:
        resp = requests.get(url, params=params, headers=_HTTP_HEADERS, timeout=8)
        resp.raise_for_status()
        roll_data = (resp.json().get("data") or {}).get("roll_data") or []
        if roll_data:
            items: list[FlashNewsItem] = []
            for entry in roll_data:
                # 自动过滤商业推广软文，避免广告污染投研库
                if str(entry.get("is_ad") or "0") == "1":
                    continue
                content = str(entry.get("content") or entry.get("brief") or "").strip()
                if not content:
                    continue
                item_id = entry.get("id")
                detail_url = (
                    f"https://www.cls.cn/detail/{item_id}"
                    if item_id
                    else str(entry.get("shareurl") or "").strip()
                )
                title = _extract_title(str(entry.get("title") or ""), content)
                pub_at = _unix_to_cn_str(entry.get("ctime"))
                # 财联社编辑后台将红字加粗重点电报标记为 A 级或 B 级（普通日常为 C 级）
                lvl = str(entry.get("level") or "C").upper().strip()
                is_vip = lvl in ("A", "B") or bool(entry.get("bold"))
                items.append(
                    FlashNewsItem(
                        source="cls",
                        source_name="财联社电报",
                        title=title,
                        content=content,
                        url=detail_url,
                        published_at=pub_at,
                        is_vip=is_vip,
                    )
                )
            return items
    except Exception as exc:
        logger.warning("财联社原生字段增强请求异常，自动回退 AKShare 标准接口: %s", exc)

    # 兜底方案：AKShare 封装调用
    df = ak.stock_news_global_cls(symbol="全部")
    fallback_items: list[FlashNewsItem] = []
    if df is None or df.empty:
        return fallback_items

    for _, row in df.iterrows():
        content = str(row.get("内容") or "").strip()
        if not content or content.lower() == "nan":
            continue
        title = _extract_title(str(row.get("标题") or ""), content)
        pub_at = _normalize_datetime(row.get("发布时间"), row.get("发布日期"))
        fallback_items.append(
            FlashNewsItem(
                source="cls",
                source_name="财联社电报",
                title=title,
                content=content,
                url="",
                published_at=pub_at,
                is_vip=False,
            )
        )
    return fallback_items


def _fetch_wscn_global() -> list[FlashNewsItem]:
    """
    拉取华尔街见闻 7×24 全球实时快讯（补齐外资大行研报、美联储与跨市场宏观视角）。
    自带官方原文链接 uri 与重要度 score（score >= 2 为华尔街见闻官方标红重磅快讯）。
    """
    url = "https://api-one-wscn.awtmt.com/apiv1/content/lives"
    resp = requests.get(
        url,
        params={"channel": "global-channel", "limit": 25},
        headers=_HTTP_HEADERS,
        timeout=8,
    )
    resp.raise_for_status()
    raw_items = (resp.json().get("data") or {}).get("items") or []

    items: list[FlashNewsItem] = []
    for entry in raw_items:
        main_txt = str(entry.get("content_text") or "").strip()
        if not main_txt:
            raw_html = str(entry.get("content") or "")
            main_txt = _HTML_TAG_RE.sub("", raw_html).strip()
        more_html = str(entry.get("content_more") or "").strip()
        if more_html:
            more_txt = _HTML_TAG_RE.sub("", more_html).strip()
            if more_txt:
                main_txt = f"{main_txt}\n{more_txt}"

        if not main_txt:
            continue

        item_id = entry.get("id")
        uri = str(entry.get("uri") or "").strip()
        if not uri and item_id:
            uri = f"https://wallstreetcn.com/livenews/{item_id}"

        title = _extract_title(str(entry.get("title") or ""), main_txt)
        pub_at = _unix_to_cn_str(entry.get("display_time"))
        score = int(entry.get("score") or 1)
        items.append(
            FlashNewsItem(
                source="wscn",
                source_name="华尔街见闻",
                title=title,
                content=main_txt,
                url=uri,
                published_at=pub_at,
                is_vip=(score >= 2),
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
    并发采集四大黄金 7×24 快讯源，按 财联社 -> 华尔街见闻 -> 同花顺 -> 富途 优先级合并输出。
    全部四个信源均携带官方可点击原文详情页链接。
    """
    providers: list[tuple[str, Callable[[], list[FlashNewsItem]]]] = [
        ("cls", _fetch_cls_telegraph),
        ("wscn", _fetch_wscn_global),
        ("ths", _fetch_ths_global),
        ("futu", _fetch_futu_global),
    ]

    results_by_source: dict[str, list[FlashNewsItem]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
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
