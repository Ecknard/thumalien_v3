"""src/training/evaluate.py — Évaluation complète du modèle."""
import json
import logging
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from src.models.fake_news_detector import FakeNewsDetector, LABELS

logger = logging.getLogger(__name__)


def evaluate_model(samples: list[dict], model_path: str | None = None, output_path=None) -> dict:
    detector = FakeNewsDetector(model_name=model_path) if model_path else FakeNewsDetector()
    texts  = [s["text"]  for s in samples]
    labels = [s["label"] for s in samples]
    preds  = detector.predict_batch(texts)
    pred_labels = [p["label"]             for p in preds]
    pred_confs  = [p["confidence"]        for p in preds]

    class_report = classification_report(labels, pred_labels, target_names=LABELS, output_dict=True)
    results = {
        "num_samples": len(samples),
        "accuracy":    round(accuracy_score(labels, pred_labels), 4),
        "f1_macro":    round(f1_score(labels, pred_labels, average="macro",    zero_division=0), 4),
        "f1_weighted": round(f1_score(labels, pred_labels, average="weighted", zero_division=0), 4),
        "precision":   round(precision_score(labels, pred_labels, average="macro", zero_division=0), 4),
        "recall":      round(recall_score(labels, pred_labels, average="macro",    zero_division=0), 4),
        "confidence_mean": round(float(np.mean(pred_confs)), 4),
        "per_class": {l: {"precision": round(class_report[l]["precision"],4),
                          "recall":    round(class_report[l]["recall"],4),
                          "f1":        round(class_report[l]["f1-score"],4),
                          "support":   class_report[l]["support"]}
                      for l in LABELS if l in class_report},
    }

    print(f"\n{'═'*50}\n  📊 ÉVALUATION ({len(samples)} samples)")
    print(f"  Accuracy:{results['accuracy']:.1%} | F1:{results['f1_macro']:.1%}")
    for l in LABELS:
        if l in results["per_class"]:
            m = results["per_class"][l]
            print(f"  {l:10s} — F1:{m['f1']:.1%} P:{m['precision']:.1%} R:{m['recall']:.1%}")
    print(f"{'═'*50}\n")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    return results
