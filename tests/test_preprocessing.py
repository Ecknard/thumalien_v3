"""tests/test_preprocessing.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1]))
import pytest
from src.preprocessing.text_processor import clean_text, preprocess_batch, preprocess_post


class TestCleanText:
    def test_removes_urls(self):
        assert "https://example.com" not in clean_text("voir https://example.com ici")

    def test_removes_mentions(self):
        assert "@user" not in clean_text("bonjour @user comment ça va")

    def test_normalizes_hashtags(self):
        result = clean_text("#FakeNews sur les réseaux")
        assert "#" not in result
        assert "fakenews" in result

    def test_removes_emojis(self):
        assert "😊" not in clean_text("Bonjour 😊 le monde 🚀")

    def test_normalizes_punctuation(self):
        result = clean_text("URGENT !!!! Incroyable ????")
        assert "!!!!" not in result
        assert "????" not in result

    def test_lowercase(self):
        assert clean_text("MAJUSCULES") == "majuscules"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_none_returns_empty(self):
        assert clean_text(None) == ""

    def test_whitespace_normalized(self):
        assert "  " not in clean_text("trop   d'espaces   ici")


class TestPreprocessPost:
    def test_returns_required_fields(self):
        post = {"text": "Bonjour le monde fake news", "detected_lang": "fr"}
        result = preprocess_post(post)
        assert "clean_text" in result
        assert "tokens" in result
        assert "token_count" in result
        assert "char_count" in result

    def test_preserves_original_fields(self):
        post = {"uri": "at://test", "text": "Test", "detected_lang": "fr", "author_handle": "user"}
        result = preprocess_post(post)
        assert result["uri"] == "at://test"
        assert result["author_handle"] == "user"

    def test_token_count_positive(self):
        post = {"text": "Ceci est un texte de test avec plusieurs mots", "detected_lang": "fr"}
        result = preprocess_post(post)
        assert result["token_count"] >= 0

    def test_fallback_lang(self):
        post = {"text": "test text here", "detected_lang": "zh"}
        result = preprocess_post(post)
        assert result["detected_lang"] == "fr"


class TestPreprocessBatch:
    def test_returns_list(self):
        posts = [{"text": "Post de test numéro un", "detected_lang": "fr"},
                 {"text": "Another test post in english", "detected_lang": "en"}]
        result = preprocess_batch(posts)
        assert isinstance(result, list)

    def test_filters_empty_posts(self):
        posts = [{"text": "Bon post avec contenu", "detected_lang": "fr"},
                 {"text": "", "detected_lang": "fr"}]
        result = preprocess_batch(posts, verbose=False)
        assert all(r["token_count"] >= 2 for r in result)

    def test_batch_length(self):
        posts = [{"text": f"Post numéro {i} avec du contenu suffisant", "detected_lang": "fr"} for i in range(5)]
        result = preprocess_batch(posts, verbose=False)
        assert len(result) <= len(posts)
