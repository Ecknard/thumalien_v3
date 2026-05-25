"""tests/test_collector.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1]))
import pytest
from unittest.mock import MagicMock, patch


class TestCollectionStats:
    def test_import(self):
        from src.collector.bluesky_client import CollectionStats
        stats = CollectionStats()
        assert stats.total_fetched == 0
        assert stats.total_kept == 0
        assert stats.errors == 0

    def test_keep_rate_zero_division(self):
        from src.collector.bluesky_client import CollectionStats
        stats = CollectionStats()
        d = stats.to_dict()
        assert d["keep_rate"] == 0.0

    def test_keep_rate_calculation(self):
        from src.collector.bluesky_client import CollectionStats
        stats = CollectionStats()
        stats.total_fetched = 100
        stats.total_kept = 75
        d = stats.to_dict()
        assert d["keep_rate"] == 0.75

    def test_to_dict_keys(self):
        from src.collector.bluesky_client import CollectionStats
        stats = CollectionStats()
        d = stats.to_dict()
        assert "total_fetched" in d
        assert "total_kept" in d
        assert "keep_rate" in d
        assert "duration_seconds" in d
        assert "errors" in d


class TestDetectLang:
    def test_fr_detection(self):
        from src.collector.bluesky_client import _detect_lang
        result = _detect_lang("Bonjour le monde, ceci est un texte en français")
        assert result == "fr"

    def test_en_detection(self):
        from src.collector.bluesky_client import _detect_lang
        result = _detect_lang("Hello world, this is a text in english language")
        assert result == "en"

    def test_unsupported_lang_returns_none(self):
        from src.collector.bluesky_client import _detect_lang
        result = _detect_lang("これは日本語のテキストです")
        assert result is None

    def test_empty_text_returns_none(self):
        from src.collector.bluesky_client import _detect_lang
        result = _detect_lang("")
        assert result is None


class TestBlueskyCollectorInit:
    def test_collector_import(self):
        from src.collector.bluesky_client import BlueskyCollector
        assert BlueskyCollector is not None

    def test_supported_langs_default(self):
        from src.collector.bluesky_client import SUPPORTED_LANGS
        assert "fr" in SUPPORTED_LANGS
        assert "en" in SUPPORTED_LANGS
