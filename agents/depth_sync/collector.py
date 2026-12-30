"""
三大免费深度投研信源（东财行业研报 + 第一财经产业长文 + 华尔街见闻深度）增量并发采集器。
核心性能优化（WHY）：
  每小时轮询时，先拉取三家的轻量目录列表，与本地 SQLite 的 depth_articles.url 唯一索引做毫秒级差集比对，
  【仅对库内尚未存在的新文章发起详情页正文请求】，避免每小时重复下载几百篇旧长文。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import html
import re
from typing import Callable

import requests

from core.config import get_logger
from core.storage.news_db import DepthArticleItem, NewsRepository

logger = get_logger("agents.depth_sync.collector")

_CN_TZ = timezone(timedelta(hours=8))
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NL_RE = re.compile(r"\n{3,}")
# 清理华尔街见闻底部固定会员推广与免责套话，保留纯净研报拆解正文
_WSCN_FOOTER_RE = re.compile(
    r"~{4,}[\s\S]*$|更详细的解读，包括实时解读[\s\S]*$|风险提示及免责条款[\s\S]*$"
)

_TRADING_DESK_SIGNALS: tuple[str, ...] = (
    "追风交易台",
    "高盛分析师",
    "高盛认为",
    "高盛预计",
    "摩根士丹利",
    "大摩分析师",
    "摩根大通",
    "瑞银分析师",
    "美银证券",
    "花旗分析师",
    "伯恩斯坦",
)


def _clean_html_to_paragraphs(raw_html: str) -> str:
    """将 HTML 正文清洗为保留段落结构的纯文本。"""
    if not raw_html:
        return ""
    txt = re.sub(r"<(script|style)[^>]*>[\s\S]*?</\1>", "", raw_html, flags=re.IGNORECASE)
    txt = re.sub(r"</?(p|div|br|li|h1|h2|h3|h4|tr)[^>]*>", "\n", txt, flags=re.IGNORECASE)
    txt = _TAG_RE.sub("", txt)
    txt = html.unescape(txt)
    lines = [re.sub(r"[ \t\u3000]+", " ", line).strip() for line in txt.splitlines()]
    cleaned = "\n\n".join(line for line in lines if line)
    return _MULTI_NL_RE.sub("\n\n", cleaned).strip()


def _detect_trading_desk(title: str, raw_body: str) -> bool:
    """识别文章是否属于《追风交易台》或外资顶级投行最新研报深度拆解。"""
    merged = f"{title}\n{raw_body}"
    return any(sig in merged for sig in _TRADING_DESK_SIGNALS)


def _sync_eastmoney_industry_reports(repo: NewsRepository) -> list[DepthArticleItem]:
    """增量抓取东方财富研报中心最新持牌券商【行业深度研报】（qType=1，附原版 PDF 链接）。"""
    now_dt = datetime.now(_CN_TZ)
    begin_dt = (now_dt - timedelta(days=2)).strftime("%Y-%m-%d")
    end_dt = now_dt.strftime("%Y-%m-%d")

    session = requests.Session()
    session.headers.update(_HEADERS)

    resp = session.get(
        "https://reportapi.eastmoney.com/report/list",
        params={"pageNo": 1, "pageSize": 30, "qType": 1, "beginTime": begin_dt, "endTime": end_dt},
        timeout=12,
    ).json()

    candidates: list[tuple[str, dict]] = []
    for item in resp.get("data") or []:
        info_code = str(item.get("infoCode") or "").strip()
        if info_code:
            url = f"https://data.eastmoney.com/report/zw_industry.jshtml?infocode={info_code}"
            candidates.append((url, item))

    unseen_urls = repo.filter_unseen_depth_urls([u for u, _ in candidates])
    todo = [(u, it) for u, it in candidates if u in unseen_urls]
    if not todo:
        return []

    def _pull_detail(pair: tuple[str, dict]) -> DepthArticleItem | None:
        detail_url, meta = pair
        info_code = str(meta.get("infoCode")).strip()
        try:
            # 复用 Session 长连接并降低并发度至 3，避免东财服务端因瞬间大量新建 TLS 握手主动断开 SSL
            page_html = session.get(detail_url, timeout=10).text
            m = re.search(r'class="ctx-content"[^>]*>([\s\S]*?)</div>', page_html)
            body = _clean_html_to_paragraphs(m.group(1)) if m else ""
            if len(body) < 350:
                return None

            org = str(meta.get("orgSName") or "券商研究所").strip()
            ind_name = str(meta.get("indvInduName") or meta.get("industryName") or "行业策略").strip()
            raw_pub = str(meta.get("publishDate") or "")[:19]
            pub_at = raw_pub if len(raw_pub) == 19 else f"{raw_pub[:10]} 09:00:00"
            pdf_url = f"https://pdf.dfcfw.com/pdf/H3_{info_code}_1.pdf"
            title = str(meta.get("title") or "").strip()
            return DepthArticleItem(
                source="em_report",
                source_name="东财行业研报",
                category=ind_name,
                author_or_org=org,
                title=title,
                content=body,
                url=detail_url,
                pdf_url=pdf_url,
                published_at=pub_at,
                is_trading_desk=False,
            )
        except Exception as exc:
            logger.debug("单篇东财研报抓取跳过 (%s): %s", info_code, exc)
            return None

    fetched: list[DepthArticleItem] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for res in pool.map(_pull_detail, todo):
            if res is not None:
                fetched.append(res)
    return fetched


def _sync_yicai_depth_articles(repo: NewsRepository) -> list[DepthArticleItem]:
    """增量抓取第一财经最新产业与宏观深度长文（剔除 /brief/ 快讯与不足 700 字的短讯）。"""
    session = requests.Session()
    session.headers.update(_HEADERS)
    feed: list[dict] = []
    for pg in (1, 2):
        chunk = session.get(
            f"https://www.yicai.com/api/ajax/getlatest?page={pg}&pagesize=20",
            timeout=10,
        ).json()
        if isinstance(chunk, list):
            feed.extend(chunk)

    candidates: list[tuple[str, dict]] = []
    seen_local: set[str] = set()
    for item in feed:
        rel_url = str(item.get("url") or "").strip()
        if not rel_url.startswith("/news/"):
            continue
        full_url = f"https://www.yicai.com{rel_url}"
        if full_url not in seen_local:
            seen_local.add(full_url)
            candidates.append((full_url, item))

    unseen_urls = repo.filter_unseen_depth_urls([u for u, _ in candidates])
    todo = [(u, it) for u, it in candidates if u in unseen_urls]
    if not todo:
        return []

    def _pull_yicai(pair: tuple[str, dict]) -> DepthArticleItem | None:
        full_url, meta = pair
        try:
            page_html = session.get(full_url, timeout=10).text
            m = re.search(r'id="multi-text"[^>]*>([\s\S]*?)</div>', page_html)
            if not m:
                return None
            ps = re.findall(r"<p[^>]*>([\s\S]*?)</p>", m.group(1))
            body = "\n\n".join(
                _clean_html_to_paragraphs(p) for p in ps if len(_clean_html_to_paragraphs(p)) > 6
            ).strip()
            if len(body) < 700:
                return None

            raw_dt = str(meta.get("CreateDate") or "").replace("T", " ")[:19]
            if len(raw_dt) < 16:
                raw_dt = datetime.now(_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            return DepthArticleItem(
                source="yicai",
                source_name="第一财经深度",
                category=str(meta.get("ChannelName") or "产业").strip(),
                author_or_org=str(meta.get("NewsAuthor") or "第一财经").strip(),
                title=str(meta.get("NewsTitle") or "").strip(),
                content=body,
                url=full_url,
                pdf_url="",
                published_at=raw_dt,
                is_trading_desk=False,
            )
        except Exception:
            return None

    fetched: list[DepthArticleItem] = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for res in pool.map(_pull_yicai, todo):
            if res is not None:
                fetched.append(res)
    return fetched


def _sync_wscn_free_depth(repo: NewsRepository) -> list[DepthArticleItem]:
    """
    增量抓取华尔街见闻免费深度长文（跳过 is_priced VIP 锁文，自动识别并标记《追风交易台》与外资大行研报拆解）。
    """
    raw_resources: list[dict] = []
    cursor = ""
    for _ in range(2):
        params: dict[str, object] = {"channel": "global", "accept": "article", "limit": 20}
        if cursor:
            params["cursor"] = cursor
        flow = requests.get(
            "https://api-one-wscn.awtmt.com/apiv1/content/information-flow",
            params=params,
            headers=_HEADERS,
            timeout=10,
        ).json()
        data = flow.get("data") or {}
        cursor = str(data.get("next_cursor") or "")
        for it in data.get("items") or []:
            res = it.get("resource") or {}
            if res.get("id") and not res.get("is_priced"):
                raw_resources.append(res)
        if not cursor:
            break

    candidates: list[tuple[str, dict]] = []
    seen_local: set[str] = set()
    for res in raw_resources:
        aid = res["id"]
        uri = str(res.get("uri") or f"https://wallstreetcn.com/articles/{aid}").strip()
        if uri not in seen_local:
            seen_local.add(uri)
            candidates.append((uri, res))

    unseen_urls = repo.filter_unseen_depth_urls([u for u, _ in candidates])
    todo = [(u, r) for u, r in candidates if u in unseen_urls]
    if not todo:
        return []

    def _pull_wscn(pair: tuple[str, dict]) -> DepthArticleItem | None:
        uri, res = pair
        aid = res["id"]
        art_resp = requests.get(
            f"https://api-one-wscn.awtmt.com/apiv1/content/articles/{aid}?extract=0",
            headers=_HEADERS,
            timeout=10,
        ).json()
        art = art_resp.get("data") or {}
        raw_body = _clean_html_to_paragraphs(str(art.get("content") or ""))
        if len(raw_body) < 550:
            return None

        title = str(art.get("title") or res.get("title") or "").strip()
        is_desk = _detect_trading_desk(title, raw_body)
        clean_body = _WSCN_FOOTER_RE.sub("", raw_body).strip() or raw_body

        ts = art.get("display_time") or res.get("display_time")
        pub_at = (
            datetime.fromtimestamp(int(ts), tz=_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            if ts
            else datetime.now(_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        )
        author = ((art.get("author") or {}).get("display_name")) or "华尔街见闻"
        if is_desk and "追风交易台" not in author:
            author = f"追风交易台/{author}"

        return DepthArticleItem(
            source="wscn_depth",
            source_name="华尔街见闻深度",
            category="追风交易台·外资研报" if is_desk else "全球宏观与科技",
            author_or_org=author,
            title=title,
            content=clean_body,
            url=uri,
            pdf_url="",
            published_at=pub_at,
            is_trading_desk=is_desk,
        )

    fetched: list[DepthArticleItem] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for out in pool.map(_pull_wscn, todo):
            if out is not None:
                fetched.append(out)
    return fetched


def collect_incremental_depth_articles(repo: NewsRepository) -> list[DepthArticleItem]:
    """并发执行三大深度信源的增量差集抓取，单源网络波动自动隔离不影响其余两家入库。"""
    providers: list[tuple[str, Callable[[NewsRepository], list[DepthArticleItem]]]] = [
        ("em_report", _sync_eastmoney_industry_reports),
        ("yicai", _sync_yicai_depth_articles),
        ("wscn_depth", _sync_wscn_free_depth),
    ]

    all_items: list[DepthArticleItem] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_map = {pool.submit(fn, repo): name for name, fn in providers}
        for fut in as_completed(fut_map):
            src_key = fut_map[fut]
            try:
                arr = fut.result()
                all_items.extend(arr)
                logger.info("深度源 [%s] 增量抓取新长文: %s 篇", src_key, len(arr))
            except Exception as exc:
                logger.warning("深度源 [%s] 增量同步异常（已隔离跳过）: %s", src_key, exc)

    # 按发布时间升序写入，使自增主键顺序与时间线一致
    all_items.sort(key=lambda x: x.published_at)
    return all_items
