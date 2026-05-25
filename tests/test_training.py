"""tests/test_training.py"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parents[1]))
import pytest
import torch
from unittest.mock import MagicMock


class TestFakeNewsDataset:
    def test_example_samples_not_empty(self):
        from src.training.dataset import EXAMPLE_SAMPLES
        assert len(EXAMPLE_SAMPLES) > 0

    def test_example_samples_have_required_fields(self):
        from src.training.dataset import EXAMPLE_SAMPLES
        for sample in EXAMPLE_SAMPLES:
            assert "text" in sample
            assert "label" in sample
            assert sample["label"] in ["fake", "douteux", "fiable"]

    def test_example_samples_label_balance(self):
        from src.training.dataset import EXAMPLE_SAMPLES
        labels = [s["label"] for s in EXAMPLE_SAMPLES]
        assert "fake" in labels
        assert "fiable" in labels

    def test_dataset_len(self):
        from src.training.dataset import FakeNewsDataset, EXAMPLE_SAMPLES
        from transformers import AutoTokenizer
        tokenizer = MagicMock()
        tokenizer.side_effect = lambda text, **kwargs: {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]])
        }
        ds = FakeNewsDataset(EXAMPLE_SAMPLES[:5], tokenizer)
        assert len(ds) == 5


class TestEvaluate:
    def test_evaluate_import(self):
        from src.training.evaluate import evaluate_model
        assert evaluate_model is not None

    def test_compute_metrics_structure(self):
        from src.training.evaluate import evaluate_model
        import numpy as np
        assert callable(evaluate_model)


class TestEnergyTracker:
    def test_import(self):
        from src.monitoring.energy_tracker import EnergyTracker
        assert EnergyTracker is not None

    def test_get_summary_empty(self):
        from src.monitoring.energy_tracker import EnergyTracker
        tracker = EnergyTracker()
        summary = tracker.get_summary()
        assert "total_emissions_kg_co2" in summary
        assert "total_duration_seconds" in summary

    def test_track_context_manager(self):
        from src.monitoring.energy_tracker import EnergyTracker
        tracker = EnergyTracker()
        with tracker.track("test_op", n_samples=10):
            result = 2 + 2
        assert result == 4
        summary = tracker.get_summary()
        assert summary["num_tasks"] >= 1

    def test_record_duration(self):
        from src.monitoring.energy_tracker import EnergyTracker
        import time
        tracker = EnergyTracker()
        with tracker.track("duration_test"):
            time.sleep(0.1)
        assert tracker.reports[0]["duration_seconds"] >= 0.05
