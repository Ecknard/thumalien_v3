"""src/training/train.py — Fine-tuning avec HuggingFace Trainer."""
import json
import logging
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          EarlyStoppingCallback, Trainer, TrainingArguments, DataCollatorWithPadding)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from config import get_settings
from src.models.fake_news_detector import ID2LABEL, LABEL2ID, LABELS
from src.monitoring.energy_tracker import EnergyTracker
from src.training.dataset import FakeNewsDataset, EXAMPLE_SAMPLES

logger = logging.getLogger(__name__)


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":  round(accuracy_score(labels, preds), 4),
        "f1_macro":  round(f1_score(labels, preds, average="macro", zero_division=0), 4),
        "precision": round(precision_score(labels, preds, average="macro", zero_division=0), 4),
        "recall":    round(recall_score(labels, preds, average="macro", zero_division=0), 4),
    }


def train(data_path=None, output_dir=None, base_model=None, epochs=4,
          batch_size=8, learning_rate=3e-5, test_size=0.2, use_example_data=False) -> dict:
    settings = get_settings()
    output_dir = Path(output_dir or settings.finetuned_model_path)
    base_model = base_model or settings.fake_news_model
    output_dir.mkdir(parents=True, exist_ok=True)
    tracker = EnergyTracker()

    print(f"\n{'═'*60}\n  🤖 FINE-TUNING — {base_model}\n{'═'*60}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    if data_path and Path(data_path).exists():
        with open(data_path, encoding="utf-8") as f:
            samples = json.load(f)
    else:
        logger.warning("Dataset d'exemple utilisé (%d samples)", len(EXAMPLE_SAMPLES))
        samples = EXAMPLE_SAMPLES

    train_s, val_s = train_test_split(samples, test_size=test_size, random_state=42,
                                       stratify=[s["label"] for s in samples])
    train_ds = FakeNewsDataset(train_s, tokenizer, settings.max_token_length)
    val_ds   = FakeNewsDataset(val_s,   tokenizer, settings.max_token_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True)

    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate, weight_decay=0.01, warmup_ratio=0.1,
        evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1_macro",
        greater_is_better=True, save_total_limit=2, fp16=False,
        logging_steps=10, report_to="none", seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      compute_metrics=compute_metrics, data_collator=DataCollatorWithPadding(tokenizer),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])

    with tracker.track("fine_tuning", n_samples=len(train_s)):
        result = trainer.train()

    eval_res = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {
        "base_model": base_model, "output_dir": str(output_dir),
        "train_samples": len(train_s), "val_samples": len(val_s),
        "train_loss": round(result.training_loss, 4),
        "eval_accuracy":  eval_res.get("eval_accuracy", 0),
        "eval_f1_macro":  eval_res.get("eval_f1_macro", 0),
        "eval_precision": eval_res.get("eval_precision", 0),
        "eval_recall":    eval_res.get("eval_recall", 0),
    }
    with open(output_dir / "training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    tracker.save_report(str(output_dir / "training_energy.json"))

    print(f"  ✅ F1:{metrics['eval_f1_macro']:.1%} | Acc:{metrics['eval_accuracy']:.1%}")
    return metrics
