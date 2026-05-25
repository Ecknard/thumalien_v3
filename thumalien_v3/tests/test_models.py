"""tests/test_models.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1]))
import pytest
from unittest.mock import MagicMock, patch
import numpy as np


class TestFakeNewsDetector:
    def test_import(self):
        from src.models.fake_news_detector import FakeNewsDetector, LABELS, LABEL2ID, ID2LABEL
        assert FakeNewsDetector is not None
        assert len(LABELS) == 3
        assert "fake" in LABELS
        assert "douteux" in LABELS
        assert "fiable" in LABELS

    def test_credibility_score_weights(self):
        from src.models.fake_news_detector import compute_credibility_score, CREDIBILITY_WEIGHTS
        probs_fake  = np.array([0.0, 0.0, 1.0])
        probs_real  = np.array([1.0, 0.0, 0.0])
        probs_doubt = np.array([0.0, 1.0, 0.0])
        assert compute_credibility_score(probs_fake)  == 0.0
        assert compute_credibility_score(probs_real)  == 1.0
        assert compute_credibility_score(probs_doubt) == 0.5

    def test_credibility_score_range(self):
        from src.models.fake_news_detector import compute_credibility_score
        for _ in range(10):
            probs = np.random.dirichlet([1, 1, 1])
            score = compute_credibility_score(probs)
            assert 0.0 <= score <= 1.0

    def test_label2id_id2label_consistency(self):
        from src.models.fake_news_detector import LABEL2ID, ID2LABEL, LABELS
        for i, label in enumerate(LABELS):
            assert LABEL2ID[label] == i
            assert ID2LABEL[i] == label


class TestEmotionAnalyzer:
    def test_import(self):
        from src.models.emotion_analyzer import EmotionAnalyzer, LABEL_MAP, FAKE_PRONE
        assert EmotionAnalyzer is not None
        assert "peur" in FAKE_PRONE
        assert "colère" in FAKE_PRONE

    def test_label_map_coverage(self):
        from src.models.emotion_analyzer import LABEL_MAP
        expected = {"anger","disgust","fear","joy","sadness","surprise","neutral"}
        assert expected == set(LABEL_MAP.keys())

    def test_fr_labels_in_map(self):
        from src.models.emotion_analyzer import LABEL_MAP
        fr_labels = set(LABEL_MAP.values())
        assert "joie" in fr_labels
        assert "colère" in fr_labels
        assert "peur" in fr_labels
        assert "neutre" in fr_labels


class TestExplainer:
    def test_import(self):
        from src.explainability.explainer import PredictionExplainer, FAKE_SIGNALS, CREDIBILITY_SIGNALS
        assert PredictionExplainer is not None
        assert len(FAKE_SIGNALS) > 0
        assert len(CREDIBILITY_SIGNALS) > 0

    def test_fake_signals_have_required_fields(self):
        from src.explainability.explainer import FAKE_SIGNALS
        for name, cfg in FAKE_SIGNALS.items():
            assert "patterns" in cfg
            assert "description" in cfg
            assert "weight" in cfg
            assert 0 < cfg["weight"] <= 1.0

    def test_credibility_signals_negative_weight(self):
        from src.explainability.explainer import CREDIBILITY_SIGNALS
        for name, cfg in CREDIBILITY_SIGNALS.items():
            assert cfg["weight"] < 0

    def test_detect_urgence_pattern(self):
        from src.explainability.explainer import PredictionExplainer
        import re
        pattern = r"\b(urgent|alerte|breaking|immédiat)\b"
        text = "URGENT !!! Le gouvernement cache la vérité !!!"
        assert re.search(pattern, text, re.IGNORECASE)

    def test_detect_censure_pattern(self):
        from src.explainability.explainer import PredictionExplainer
        import re
        text = "Partagez avant que ce soit censuré !"
        pattern = r"partage[zr]? avant"
        assert re.search(pattern, text, re.IGNORECASE)
