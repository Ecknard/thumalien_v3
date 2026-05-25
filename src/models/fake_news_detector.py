"""
src/models/fake_news_detector.py
Détecteur de fake news : 3 labels, score continu [0,1].
"""
import logging
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from config import get_settings

logger = logging.getLogger(__name__)

LABELS = ["fiable", "douteux", "fake"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
CREDIBILITY_WEIGHTS = np.array([1.0, 0.5, 0.0])


def compute_credibility_score(probs: np.ndarray) -> float:
    return float(np.dot(probs, CREDIBILITY_WEIGHTS))


class FakeNewsDetector:
    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resolved = self._resolve_model(model_name or settings.fake_news_model, settings.finetuned_model_path)
        logger.info("Chargement modèle '%s' sur %s...", resolved, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(resolved)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            resolved, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
            ignore_mismatched_sizes=True).to(self.device)
        self.model.eval()
        self.model_name = resolved
        self.max_length = settings.max_token_length
        self.batch_size = settings.batch_size

    @staticmethod
    def _resolve_model(model_name: str, finetuned_path: Path) -> str:
        if Path(model_name).exists() and (Path(model_name) / "config.json").exists():
            return model_name
        if finetuned_path.exists() and (finetuned_path / "config.json").exists():
            return str(finetuned_path)
        return model_name

    def _forward(self, texts: list[str]) -> np.ndarray:
        inputs = self.tokenizer(texts, return_tensors="pt", truncation=True,
                                max_length=self.max_length, padding=True).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def _build_result(self, probs: np.ndarray) -> dict:
        idx = int(np.argmax(probs))
        return {
            "label": LABELS[idx],
            "confidence": float(probs[idx]),
            "credibility_score": round(compute_credibility_score(probs), 4),
            "scores": {l: round(float(p), 4) for l, p in zip(LABELS, probs)},
        }

    def predict(self, text: str) -> dict:
        if not text or not text.strip():
            return {"label": "douteux", "confidence": 0.0, "credibility_score": 0.5,
                    "scores": {"fiable": 0.33, "douteux": 0.34, "fake": 0.33}}
        return self._build_result(self._forward([text])[0])

    def predict_batch(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        results = []
        for i in range(0, len(texts), self.batch_size):
            chunk = [t if t and t.strip() else "." for t in texts[i:i+self.batch_size]]
            results.extend([self._build_result(p) for p in self._forward(chunk)])
        return results
