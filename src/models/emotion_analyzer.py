"""
src/models/emotion_analyzer.py
Analyse émotionnelle avec Transformer + VADER.
"""
import logging
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from config import get_settings

logger = logging.getLogger(__name__)

LABEL_MAP = {"anger":"colère","disgust":"dégoût","fear":"peur","joy":"joie",
             "sadness":"tristesse","surprise":"surprise","neutral":"neutre"}
FAKE_PRONE = {"peur","colère","dégoût"}


class EmotionAnalyzer:
    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved = model_name or settings.emotion_model
        logger.info("Chargement EmotionAnalyzer '%s'...", resolved)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved)
        self.model = AutoModelForSequenceClassification.from_pretrained(resolved).to(self.device)
        self.model.eval()
        self.batch_size = settings.batch_size
        self.max_length = settings.max_token_length
        self._vader = SentimentIntensityAnalyzer()

    def _forward(self, texts: list[str]) -> np.ndarray:
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True,
                                max_length=self.max_length, padding=True).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def _build_result(self, probs: np.ndarray, text: str) -> dict:
        labels = self.model.config.id2label
        scores = {LABEL_MAP.get(labels.get(i, f"label_{i}"), labels.get(i, "?")):
                  round(float(p), 4) for i, p in enumerate(probs)}
        dominant = max(scores, key=scores.get)
        vader = self._vader.polarity_scores(text)["compound"]
        return {
            "dominant_emotion": dominant,
            "confidence": scores[dominant],
            "scores": scores,
            "vader_compound": round(vader, 4),
            "is_high_arousal": dominant in FAKE_PRONE,
            "valence": "positive" if vader > 0.05 else ("negative" if vader < -0.05 else "neutral"),
        }

    def analyze(self, text: str) -> dict:
        if not text or not text.strip():
            return {"dominant_emotion":"neutre","confidence":1.0,"scores":{},
                    "vader_compound":0.0,"is_high_arousal":False,"valence":"neutral"}
        return self._build_result(self._forward([text])[0], text)

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        results = []
        for i in range(0, len(texts), self.batch_size):
            chunk = [t if t and t.strip() else "." for t in texts[i:i+self.batch_size]]
            results.extend([self._build_result(p, t) for p, t in zip(self._forward(chunk), texts[i:i+self.batch_size])])
        return results
