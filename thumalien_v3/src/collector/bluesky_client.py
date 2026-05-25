"""
src/collector/bluesky_client.py
Client Bluesky avec retry tenacity, détection de langue, stats de collecte.
"""
import logging
import time
from datetime import datetime, timezone
from typing import Iterator

from atproto import Client
from atproto.exceptions import RequestException
from langdetect import detect, DetectorFactory
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential, before_sleep_log

logger = logging.getLogger(__name__)
DetectorFactory.seed = 42
SUPPORTED_LANGS = {"fr", "en"}


def _detect_lang(text: str) -> str | None:
    try:
        lang = detect(text)
        return lang if lang in SUPPORTED_LANGS else None
    except Exception:
        return None


class CollectionStats:
    def __init__(self):
        self.total_fetched = 0
        self.total_kept = 0
        self.total_filtered_lang = 0
        self.total_filtered_empty = 0
        self.errors = 0
        self.start_time = datetime.now(timezone.utc)

    @property
    def duration_seconds(self) -> float:
        return (datetime.now(timezone.utc) - self.start_time).total_seconds()

    def to_dict(self) -> dict:
        return {
            "total_fetched": self.total_fetched,
            "total_kept": self.total_kept,
            "total_filtered_lang": self.total_filtered_lang,
            "total_filtered_empty": self.total_filtered_empty,
            "errors": self.errors,
            "keep_rate": round(self.total_kept / max(self.total_fetched, 1), 3),
            "duration_seconds": round(self.duration_seconds, 2),
        }


class BlueskyCollector:
    """Collecte les posts Bluesky avec retry automatique et détection de langue."""

    def __init__(self, handle: str, password: str, supported_langs: set = SUPPORTED_LANGS):
        self.handle = handle
        self.password = password
        self.supported_langs = supported_langs
        self.stats = CollectionStats()
        self.client = Client()
        self._login()

    @retry(retry=retry_if_exception_type(RequestException), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=1, min=1, max=8),
           before_sleep=before_sleep_log(logger, logging.WARNING), reraise=True)
    def _login(self):
        self.client.login(self.handle, self.password)
        logger.info("Connecté à Bluesky : %s", self.handle)

    @retry(retry=retry_if_exception_type(RequestException), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=1, min=1, max=8),
           before_sleep=before_sleep_log(logger, logging.WARNING), reraise=True)
    def _api_call(self, func, **kwargs):
        return func(**kwargs)

    def _normalize_post(self, post_view) -> dict | None:
        self.stats.total_fetched += 1
        try:
            record = post_view.record
            text = getattr(record, "text", None)
            if not text or not text.strip():
                self.stats.total_filtered_empty += 1
                return None
            detected_lang = _detect_lang(text)
            if self.supported_langs and detected_lang not in self.supported_langs:
                self.stats.total_filtered_lang += 1
                return None
            self.stats.total_kept += 1
            return {
                "uri": post_view.uri,
                "cid": post_view.cid,
                "author_handle": post_view.author.handle,
                "author_display_name": getattr(post_view.author, "display_name", None) or "",
                "text": text,
                "detected_lang": detected_lang or "unknown",
                "created_at": getattr(record, "created_at", None),
                "collected_at": datetime.now(timezone.utc).isoformat(),
                "like_count": getattr(post_view, "like_count", 0) or 0,
                "repost_count": getattr(post_view, "repost_count", 0) or 0,
                "reply_count": getattr(post_view, "reply_count", 0) or 0,
            }
        except Exception as e:
            self.stats.errors += 1
            logger.debug("Post ignoré : %s", e)
            return None

    def search_posts(self, query: str, lang: str | None = None, limit: int = 100, rate_limit_delay: float = 0.5) -> list[dict]:
        posts: list[dict] = []
        cursor: str | None = None
        while len(posts) < limit:
            batch_size = min(limit - len(posts), 25)
            params: dict = {"q": query, "limit": batch_size}
            if cursor:
                params["cursor"] = cursor
            if lang:
                params["lang"] = lang
            try:
                response = self._api_call(self.client.app.bsky.feed.search_posts, params=params)
            except RequestException as e:
                logger.error("Erreur API pour '%s' : %s", query, e)
                break
            for post_view in response.posts:
                normalized = self._normalize_post(post_view)
                if normalized:
                    posts.append(normalized)
            if not response.cursor:
                break
            cursor = response.cursor
            time.sleep(rate_limit_delay)
        logger.info("search_posts('%s') : %d posts collectés", query, len(posts))
        return posts

    def search_multi_keywords(self, keywords: list[str], lang: str | None = None,
                               limit_per_keyword: int = 25, rate_limit_delay: float = 1.0) -> list[dict]:
        all_posts: dict[str, dict] = {}
        for keyword in keywords:
            posts = self.search_posts(query=keyword, lang=lang, limit=limit_per_keyword, rate_limit_delay=rate_limit_delay)
            for post in posts:
                if post["uri"] not in all_posts:
                    all_posts[post["uri"]] = post
            time.sleep(rate_limit_delay)
        result = list(all_posts.values())
        logger.info("search_multi_keywords: %d posts uniques", len(result))
        return result

    def get_timeline(self, limit: int = 50) -> list[dict]:
        try:
            response = self._api_call(self.client.get_timeline, limit=limit)
        except RequestException as e:
            logger.error("Erreur timeline : %s", e)
            return []
        posts = []
        for item in response.feed:
            normalized = self._normalize_post(item.post)
            if normalized:
                posts.append(normalized)
        return posts

    def get_stats(self) -> dict:
        return self.stats.to_dict()
