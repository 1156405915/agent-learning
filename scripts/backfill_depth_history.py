#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
历史深度长文与券商行业研报回溯同步脚本（默认回溯最近 90 天，支持礼貌限速防封 IP + 双层断点续传）。

核心特性：
  1. 【默认 90 天黄金保鲜期】：
     - 东方财富 · 持牌券商行业深度研报：默认回溯 90 天（可通过 --em-days 自定义，如 180/365）；
     - 华尔街见闻 · 免费深度长文（含《追风交易台》外资研报）：默认回溯 90 天（可通过 --wscn-days 自定义）；
     - 第一财经 · 产业深度长文：自动拉满官网滚动接口允许回溯的最大历史页深。
  2. 【礼貌限速防封服务器 IP】：
     - 单连接串行温柔抓取，每篇正文请求间带随机抖动休眠（默认 0.35~0.75 秒）；
     - 每抓取 120 篇主动轮换一次 HTTP Session，避免长连接老化触发东财 SSLEOFError；
     - 遇到 429/5xx 或网络抖动自动指数退避重试（5s -> 15s -> 30s），绝不暴力刷崩线上 IP。
  3. 【双层断点续传（随时中断、随时接着跑）】：
     - 第一层：data/backfill_checkpoint.json 实时保存各源当前回溯到的日期窗口/游标与已排查空壳列表；
     - 第二层：SQLite depth_articles.url 唯一索引兜底，已入库文章在目录阶段 0 网络请求直接跳过；
     - 支持与正在运行的 Docker 常驻容器共享写入同一个 data/news.db（WAL 并发模式，自动同步 FTS5 全文索引）。

用法示例：
  # 本地直接运行（默认东财90天 + 华尔街见闻90天 + 第一财经最大可回溯页）
  .\.venv\Scripts\python.exe scripts\backfill_depth_history.py

  # 服务器 Docker 容器后台静默执行（不占用终端，断开 SSH 仍继续跑）
  docker exec -d agents-runner python scripts/backfill_depth_history.py
  docker logs -f agents-runner
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import signal
import sys
import time

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.depth_sync.collector import (
    _HEADERS,
    _WSCN_FOOTER_RE,
    _clean_html_to_paragraphs,
    _detect_trading_desk,
)
from core.config import Settings, get_logger
from core.storage.news_db import DepthArticleItem, NewsRepository

logger = get_logger("scripts.backfill_depth")
_CN_TZ = timezone(timedelta(hours=8))

# 全局优雅退出标志：收到 Ctrl+C 或 SIGTERM 时先落盘当前批次与断点再安全退出
_STOP_REQUESTED = False


def _handle_stop_signal(signum: int, _frame: object) -> None:
    """捕获中断信号，允许当前文章安全落盘并保存断点文件后再退出。"""
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    logger.warning("收到中断信号 (%s)，正在保存当前断点进度并安全退出...", signum)


signal.signal(signal.SIGINT, _handle_stop_signal)
signal.signal(signal.SIGTERM, _handle_stop_signal)


class CheckpointStore:
    """
    轻量级 JSON 断点续传状态管理器。
    记录各信源已完成的日期游标，以及已检查但因字数不足/无摘要而跳过的 URL 短指纹，避免重跑时反复请求空壳页。
    """

    def __init__(self, path: Path, *, reset: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset and self.path.is_file():
            self.path.unlink()
        self.data: dict = self._load()

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "em_next_end_date": "",
            "em_done": False,
            "wscn_cursor": "",
            "wscn_oldest_date": "",
            "wscn_done": False,
            "yicai_next_page": 1,
            "yicai_done": False,
            "skipped_url_hashes": [],
        }

    def save(self) -> None:
        """将最新断点状态原子级写回磁盘（限制空壳缓存集合大小防止文件无限增长）。"""
        hashes = self.data.get("skipped_url_hashes") or []
        if len(hashes) > 15000:
            self.data["skipped_url_hashes"] = hashes[-15000:]
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    @staticmethod
    def _short_hash(url: str) -> str:
        return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]

    def is_known_empty(self, url: str) -> bool:
        """判断该 URL 是否在之前的运行中已被确认为空壳/短讯。"""
        if not hasattr(self, "_empty_set"):
            self._empty_set = set(self.data.get("skipped_url_hashes") or [])
        return self._short_hash(url) in self._empty_set

    def mark_empty(self, url: str) -> None:
        """标记无有效长正文的空壳 URL，下次断点续传时直接跳过。"""
        if not hasattr(self, "_empty_set"):
            self._empty_set = set(self.data.get("skipped_url_hashes") or [])
        h = self._short_hash(url)
        if h not in self._empty_set:
            self._empty_set.add(h)
            self.data.setdefault("skipped_url_hashes", []).append(h)


class PoliteHttpClient:
    """
    带随机礼貌延迟、连接池定期轮换与指数退避重试的 HTTP 客户端，保护服务器公网 IP 不被源站封禁。
    """

    def __init__(self, min_delay: float, max_delay: float) -> None:
        self.min_delay = max(0.05, min_delay)
        self.max_delay = max(self.min_delay, max_delay)
        self._req_count = 0
        self._session = self._new_session()

    @staticmethod
    def _new_session() -> requests.Session:
        s = requests.Session()
        s.headers.update(_HEADERS)
        return s

    def polite_sleep(self) -> None:
        """在两次详情页请求之间执行随机抖动休眠，模拟人类正常阅读间隔。"""
        time.sleep(random.uniform(self.min_delay, self.max_delay))

    def get(self, url: str, *, params: dict | None = None, timeout: int = 12, max_retries: int = 3) -> requests.Response:
        """发送 GET 请求；每满 120 次主动轮换底层 Session 防 SSL 断连，遇限流/网络波动自动退避重试。"""
        self._req_count += 1
        if self._req_count % 120 == 0:
            self._session.close()
            self._session = self._new_session()

        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = self._session.get(url, params=params, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    wait_s = 5 * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
                    logger.warning("源站返回状态码 %s (%s)，礼貌退避 %.1f 秒后重试...", resp.status_code, url[:60], wait_s)
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                # 发生 SSL 握手断连时立即重建全新 Session 再退避重试
                self._session.close()
                self._session = self._new_session()
                if attempt < max_retries:
                    wait_s = 4 * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
                    logger.warning("网络请求波动 (%s)，退避 %.1f 秒后第 %s 次重试...", exc.__class__.__name__, wait_s, attempt)
                    time.sleep(wait_s)

        assert last_exc is not None
        raise last_exc


def backfill_eastmoney_reports(
    repo: NewsRepository,
    ckpt: CheckpointStore,
    http: PoliteHttpClient,
    *,
    days: int,
    remaining_quota: int | None,
) -> int:
    """
    按 7 天一段从今天往回滚动拉取东方财富【行业深度研报】（默认 90 天）。
    每完成一个 7 天窗口立即保存断点日期，中断重跑可精准从上次停止的那一周继续。
    """
    if days <= 0:
        return 0
    if ckpt.data.get("em_done"):
        logger.info("[东财行业研报] 断点记录显示已完成历史回溯，跳过（如需重扫请加 --reset-checkpoint）。")
        return 0

    now_dt = datetime.now(_CN_TZ).date()
    earliest_date = now_dt - timedelta(days=days)
    saved_end = ckpt.data.get("em_next_end_date")
    window_end = datetime.strptime(saved_end, "%Y-%m-%d").date() if saved_end else now_dt

    total_added = 0
    logger.info(
        "📚 [1/3 东财行业研报] 开始回溯 | 目标区间: %s ~ %s (共 %s 天窗口)",
        earliest_date,
        window_end,
        days,
    )

    while window_end >= earliest_date and not _STOP_REQUESTED:
        window_begin = max(earliest_date, window_end - timedelta(days=6))
        b_str, e_str = window_begin.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")

        page_no = 1
        while not _STOP_REQUESTED:
            try:
                list_json = http.get(
                    "https://reportapi.eastmoney.com/report/list",
                    params={"pageNo": page_no, "pageSize": 50, "qType": 1, "beginTime": b_str, "endTime": e_str},
                ).json()
            except Exception as exc:
                logger.warning("[东财行业研报] 列表拉取失败 (%s ~ %s p%s): %s", b_str, e_str, page_no, exc)
                break

            rows = list_json.get("data") or []
            if not rows:
                break

            candidates: list[tuple[str, dict]] = []
            for item in rows:
                ic = str(item.get("infoCode") or "").strip()
                if ic:
                    u = f"https://data.eastmoney.com/report/zw_industry.jshtml?infocode={ic}"
                    if not ckpt.is_known_empty(u):
                        candidates.append((u, item))

            unseen = repo.filter_unseen_depth_urls([u for u, _ in candidates])
            todo = [(u, it) for u, it in candidates if u in unseen]

            batch_to_insert: list[DepthArticleItem] = []
            for detail_url, meta in todo:
                if _STOP_REQUESTED:
                    break
                if remaining_quota is not None and total_added + len(batch_to_insert) >= remaining_quota:
                    break

                http.polite_sleep()
                info_code = str(meta.get("infoCode")).strip()
                try:
                    page_html = http.get(detail_url).text
                except Exception as exc:
                    logger.warning("[东财行业研报] 详情跳过 (%s): %s", info_code, exc)
                    continue

                m = re.search(r'class="ctx-content"[^>]*>([\s\S]*?)</div>', page_html)
                body = _clean_html_to_paragraphs(m.group(1)) if m else ""
                if len(body) < 350:
                    ckpt.mark_empty(detail_url)
                    continue

                org = str(meta.get("orgSName") or "券商研究所").strip()
                ind_name = str(meta.get("indvInduName") or meta.get("industryName") or "行业策略").strip()
                raw_pub = str(meta.get("publishDate") or "")[:19]
                pub_at = raw_pub if len(raw_pub) == 19 else f"{raw_pub[:10]} 09:00:00"
                batch_to_insert.append(
                    DepthArticleItem(
                        source="em_report",
                        source_name="东财行业研报",
                        category=ind_name,
                        author_or_org=org,
                        title=str(meta.get("title") or "").strip(),
                        content=body,
                        url=detail_url,
                        pdf_url=f"https://pdf.dfcfw.com/pdf/H3_{info_code}_1.pdf",
                        published_at=pub_at,
                        is_trading_desk=False,
                    )
                )

            if batch_to_insert:
                inserted = repo.insert_depth_articles(batch_to_insert)
                total_added += len(inserted)
                logger.info(
                    "  [东财行业研报 %s~%s p%s] 本批入库 +%s 篇 | 本轮东财累计=%s 篇",
                    b_str,
                    e_str,
                    page_no,
                    len(inserted),
                    total_added,
                )

            ckpt.save()
            if remaining_quota is not None and total_added >= remaining_quota:
                return total_added

            total_page = int(list_json.get("TotalPage") or 1)
            if page_no >= total_page:
                break
            page_no += 1

        if _STOP_REQUESTED:
            break

        # 当前 7 天窗口全部处理完毕，推进断点游标到前一天
        window_end = window_begin - timedelta(days=1)
        ckpt.data["em_next_end_date"] = window_end.strftime("%Y-%m-%d")
        ckpt.save()

    if not _STOP_REQUESTED and window_end < earliest_date:
        ckpt.data["em_done"] = True
        ckpt.save()
        logger.info("✅ [东财行业研报] %s 天历史回溯全部完成！共新增 %s 篇。", days, total_added)

    return total_added


def backfill_wscn_articles(
    repo: NewsRepository,
    ckpt: CheckpointStore,
    http: PoliteHttpClient,
    *,
    days: int,
    remaining_quota: int | None,
) -> int:
    """
    沿华尔街见闻官方 next_cursor 时间游标向前回溯免费深度长文（默认 90 天），自动识别并加冕《追风交易台》与外资研报。
    每翻完一页（20 条）实时保存 next_cursor 断点。
    """
    if days <= 0:
        return 0
    if ckpt.data.get("wscn_done"):
        logger.info("[华尔街见闻深度] 断点记录显示已完成历史回溯，跳过。")
        return 0

    cutoff_ts = int((datetime.now(_CN_TZ) - timedelta(days=days)).timestamp())
    cutoff_str = datetime.fromtimestamp(cutoff_ts, tz=_CN_TZ).strftime("%Y-%m-%d")
    cursor = str(ckpt.data.get("wscn_cursor") or "")
    total_added = 0
    desk_added = 0
    page_idx = 0

    logger.info(
        "🌍 [2/3 华尔街见闻深度] 开始回溯 | 目标截止日期: %s (%s 天) | 续传游标: %s",
        cutoff_str,
        days,
        "已加载上次断点" if cursor else "从最新第一页开始",
    )

    while not _STOP_REQUESTED:
        page_idx += 1
        params: dict[str, object] = {"channel": "global", "accept": "article", "limit": 20}
        if cursor:
            params["cursor"] = cursor

        try:
            flow = http.get(
                "https://api-one-wscn.awtmt.com/apiv1/content/information-flow",
                params=params,
            ).json()
        except Exception as exc:
            logger.warning("[华尔街见闻深度] 列表游标请求失败: %s", exc)
            break

        data = flow.get("data") or {}
        next_cursor = str(data.get("next_cursor") or "")
        items = data.get("items") or []
        if not items:
            ckpt.data["wscn_done"] = True
            ckpt.save()
            break

        reached_cutoff = False
        candidates: list[tuple[str, dict]] = []
        oldest_in_page_str = ""

        for it in items:
            res = it.get("resource") or {}
            aid = res.get("id")
            ts = int(res.get("display_time") or 0)
            if ts > 0:
                oldest_in_page_str = datetime.fromtimestamp(ts, tz=_CN_TZ).strftime("%Y-%m-%d %H:%M")
                if ts < cutoff_ts:
                    reached_cutoff = True
                    continue
            if not aid or res.get("is_priced"):
                continue
            uri = str(res.get("uri") or f"https://wallstreetcn.com/articles/{aid}").strip()
            if not ckpt.is_known_empty(uri):
                candidates.append((uri, res))

        unseen = repo.filter_unseen_depth_urls([u for u, _ in candidates])
        todo = [(u, r) for u, r in candidates if u in unseen]

        batch_to_insert: list[DepthArticleItem] = []
        for uri, res in todo:
            if _STOP_REQUESTED:
                break
            if remaining_quota is not None and total_added + len(batch_to_insert) >= remaining_quota:
                break

            http.polite_sleep()
            aid = res["id"]
            try:
                art_json = http.get(
                    f"https://api-one-wscn.awtmt.com/apiv1/content/articles/{aid}?extract=0"
                ).json()
            except Exception as exc:
                logger.warning("[华尔街见闻深度] 单篇详情跳过 (%s): %s", aid, exc)
                continue

            art = art_json.get("data") or {}
            raw_body = _clean_html_to_paragraphs(str(art.get("content") or ""))
            if len(raw_body) < 550:
                ckpt.mark_empty(uri)
                continue

            title = str(art.get("title") or res.get("title") or "").strip()
            is_desk = _detect_trading_desk(title, raw_body)
            clean_body = _WSCN_FOOTER_RE.sub("", raw_body).strip() or raw_body
            ts = int(art.get("display_time") or res.get("display_time") or time.time())
            pub_at = datetime.fromtimestamp(ts, tz=_CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            author = ((art.get("author") or {}).get("display_name")) or "华尔街见闻"
            if is_desk and "追风交易台" not in author:
                author = f"追风交易台/{author}"

            batch_to_insert.append(
                DepthArticleItem(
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
            )

        if batch_to_insert:
            inserted = repo.insert_depth_articles(batch_to_insert)
            total_added += len(inserted)
            desk_added += sum(1 for x in inserted if x["is_trading_desk"])
            logger.info(
                "  [华尔街见闻 p%s | 回溯至 %s] 本批入库 +%s 篇 | 累计=%s 篇 (其中追风/外资=%s 篇)",
                page_idx,
                oldest_in_page_str,
                len(inserted),
                total_added,
                desk_added,
            )

        if remaining_quota is not None and total_added >= remaining_quota:
            ckpt.save()
            return total_added

        if not _STOP_REQUESTED:
            cursor = next_cursor
            ckpt.data["wscn_cursor"] = cursor
            ckpt.data["wscn_oldest_date"] = oldest_in_page_str
            if reached_cutoff or not cursor:
                ckpt.data["wscn_done"] = True
                ckpt.save()
                logger.info(
                    "✅ [华尔街见闻深度] %s 天历史回溯全部完成！共新增 %s 篇（含追风/外资研报 %s 篇）。",
                    days,
                    total_added,
                    desk_added,
                )
                break
            ckpt.save()

    return total_added


def backfill_yicai_recent_max(
    repo: NewsRepository,
    ckpt: CheckpointStore,
    http: PoliteHttpClient,
    *,
    days: int,
    remaining_quota: int | None,
) -> int:
    """
    顺带回溯第一财经滚动接口允许访问的最大近期历史页（通常约 30~50 页，翻空或超期自动停止）。
    """
    if ckpt.data.get("yicai_done"):
        logger.info("[第一财经深度] 断点记录显示已完成近期可回溯上限，跳过。")
        return 0

    cutoff_str = (datetime.now(_CN_TZ) - timedelta(days=days)).strftime("%Y-%m-%d")
    page_no = int(ckpt.data.get("yicai_next_page") or 1)
    total_added = 0

    logger.info("🏭 [3/3 第一财经深度] 开始顺带回溯接口允许的最大历史页 (从第 %s 页起)...", page_no)

    while page_no <= 80 and not _STOP_REQUESTED:
        try:
            resp = http.get(
                f"https://www.yicai.com/api/ajax/getlatest?page={page_no}&pagesize=25"
            )
            arr = resp.json() if resp.text.strip().startswith("[") else []
        except Exception as exc:
            logger.warning("[第一财经深度] 第 %s 页请求异常: %s", page_no, exc)
            break

        if not arr:
            ckpt.data["yicai_done"] = True
            ckpt.save()
            logger.info("✅ [第一财经深度] 已触达官网历史翻页上限 (第 %s 页)，共新增 %s 篇。", page_no, total_added)
            break

        reached_cutoff = False
        candidates: list[tuple[str, dict]] = []
        for item in arr:
            cd = str(item.get("CreateDate") or "")[:10]
            if cd and cd < cutoff_str:
                reached_cutoff = True
                continue
            rel = str(item.get("url") or "").strip()
            if rel.startswith("/news/"):
                full_u = f"https://www.yicai.com{rel}"
                if not ckpt.is_known_empty(full_u):
                    candidates.append((full_u, item))

        unseen = repo.filter_unseen_depth_urls([u for u, _ in candidates])
        todo = [(u, it) for u, it in candidates if u in unseen]

        batch_to_insert: list[DepthArticleItem] = []
        for full_url, meta in todo:
            if _STOP_REQUESTED:
                break
            if remaining_quota is not None and total_added + len(batch_to_insert) >= remaining_quota:
                break

            http.polite_sleep()
            try:
                page_html = http.get(full_url).text
            except Exception:
                continue

            m = re.search(r'id="multi-text"[^>]*>([\s\S]*?)</div>', page_html)
            if not m:
                ckpt.mark_empty(full_url)
                continue
            ps = re.findall(r"<p[^>]*>([\s\S]*?)</p>", m.group(1))
            body = "\n\n".join(
                _clean_html_to_paragraphs(p) for p in ps if len(_clean_html_to_paragraphs(p)) > 6
            ).strip()
            if len(body) < 700:
                ckpt.mark_empty(full_url)
                continue

            raw_dt = str(meta.get("CreateDate") or "").replace("T", " ")[:19]
            batch_to_insert.append(
                DepthArticleItem(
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
            )

        if batch_to_insert:
            inserted = repo.insert_depth_articles(batch_to_insert)
            total_added += len(inserted)
            logger.info("  [第一财经深度 p%s] 本批入库 +%s 篇 | 累计=%s 篇", page_no, len(inserted), total_added)

        if remaining_quota is not None and total_added >= remaining_quota:
            ckpt.save()
            return total_added

        if not _STOP_REQUESTED:
            page_no += 1
            ckpt.data["yicai_next_page"] = page_no
            if reached_cutoff:
                ckpt.data["yicai_done"] = True
                ckpt.save()
                break
            ckpt.save()

    return total_added


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    p = argparse.ArgumentParser(
        description="历史深度长文与行业研报回溯同步脚本（默认东财90天 + 华尔街见闻90天，带礼貌限速与断点续传）"
    )
    p.add_argument("--em-days", type=int, default=90, help="东方财富券商行业深度研报回溯天数（默认 90 天）")
    p.add_argument("--wscn-days", type=int, default=90, help="华尔街见闻免费深度长文回溯天数（默认 90 天）")
    p.add_argument("--source", choices=["all", "em", "wscn", "yicai"], default="all", help="指定仅回溯某一信源（默认 all）")
    p.add_argument("--min-delay", type=float, default=0.35, help="每篇详情请求最小间隔秒数（默认 0.35s）")
    p.add_argument("--max-delay", type=float, default=0.75, help="每篇详情请求最大间隔秒数（默认 0.75s）")
    p.add_argument("--max-articles", type=int, default=0, help="可选：限制单次运行最多新入库篇数（0 表示不限，跑完为止）")
    p.add_argument("--reset-checkpoint", action="store_true", help="重置本地断点游标文件，从最新一页重新核对扫描")
    return p


def main() -> int:
    """主入口：依次执行各信源礼貌限速历史回溯并输出库内总量统计。"""
    args = build_parser().parse_args()
    cfg = Settings.from_env()
    repo = NewsRepository(cfg.news_db_path)
    ckpt_path = cfg.news_db_path.parent / "backfill_checkpoint.json"
    ckpt = CheckpointStore(ckpt_path, reset=args.reset_checkpoint)
    http = PoliteHttpClient(args.min_delay, args.max_delay)

    quota = args.max_articles if args.max_articles > 0 else None
    start_ts = time.monotonic()
    grand_added = 0

    logger.info(
        "🚀 启动历史深度长文回溯任务 | 东财研报=%s天 | 华尔街见闻=%s天 | 礼貌限速=%.2f~%.2fs/篇 | 断点文件=%s",
        args.em_days,
        args.wscn_days,
        args.min_delay,
        args.max_delay,
        ckpt_path,
    )

    if args.source in ("all", "em") and not _STOP_REQUESTED:
        rem = (quota - grand_added) if quota is not None else None
        if rem is None or rem > 0:
            grand_added += backfill_eastmoney_reports(repo, ckpt, http, days=args.em_days, remaining_quota=rem)

    if args.source in ("all", "wscn") and not _STOP_REQUESTED:
        rem = (quota - grand_added) if quota is not None else None
        if rem is None or rem > 0:
            grand_added += backfill_wscn_articles(repo, ckpt, http, days=args.wscn_days, remaining_quota=rem)

    if args.source in ("all", "yicai") and not _STOP_REQUESTED:
        rem = (quota - grand_added) if quota is not None else None
        if rem is None or rem > 0:
            grand_added += backfill_yicai_recent_max(
                repo, ckpt, http, days=max(args.em_days, args.wscn_days), remaining_quota=rem
            )

    elapsed = time.monotonic() - start_ts
    summary = repo.get_depth_summary()
    logger.info(
        "🏁 本次历史回溯运行结束 (耗时 %.1f 秒) | 本次新增入库=%s 篇 | 当前深度库总计=%s 篇 (其中追风/外资研报=%s 篇) | 明细=%s",
        elapsed,
        grand_added,
        summary["total"],
        summary["trading_desk"],
        summary,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
