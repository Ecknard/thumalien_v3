"""src/training/dataset.py — Dataset PyTorch pour le fine-tuning."""
import json
import logging
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from src.models.fake_news_detector import LABEL2ID

logger = logging.getLogger(__name__)

EXAMPLE_SAMPLES = [
    {"text":"URGENT !!! Le gouvernement cache la vérité ! Partagez avant censure !!!","label":"fake"},
    {"text":"RÉVÉLATION CHOC : Un complot mondial. Les élites vous mentent !","label":"fake"},
    {"text":"They are hiding the truth! Share before deleted!!! BREAKING NEWS","label":"fake"},
    {"text":"ATTENTION DANGER ! Risque mortel !!! Partagez vite !","label":"fake"},
    {"text":"Ce que les médias mainstream vous cachent : la preuve exclusive !","label":"fake"},
    {"text":"Scientists reveal they have been lying for decades! Media won't show this!","label":"fake"},
    {"text":"COMPLOT révélé : Les élites manipulent depuis 50 ans !","label":"fake"},
    {"text":"URGENT: This banned treatment cures everything, doctors hide it!","label":"fake"},
    {"text":"Massive cover-up! The elite don't want you to see this!","label":"fake"},
    {"text":"INCROYABLE ! Personne n'en parle. Partagez avant censure !","label":"fake"},
    {"text":"Apparemment, des sources affirment que le gouvernement envisage de nouvelles mesures.","label":"douteux"},
    {"text":"Des rumeurs circulent sur les réseaux concernant ce sujet.","label":"douteux"},
    {"text":"Some experts suggest there might be a link, evidence remains inconclusive.","label":"douteux"},
    {"text":"Il semblerait que la situation évolue selon certains observateurs.","label":"douteux"},
    {"text":"Unconfirmed reports suggest changes are coming but nothing official yet.","label":"douteux"},
    {"text":"Selon le rapport officiel du ministère, les vaccinations ont augmenté de 15%.","label":"fiable"},
    {"text":"Étude publiée dans Nature (2024) : efficacité du traitement à 87%.","label":"fiable"},
    {"text":"L'INSEE publie ses statistiques trimestrielles sur l'emploi.","label":"fiable"},
    {"text":"According to WHO data, global vaccination rates improved significantly.","label":"fiable"},
    {"text":"Peer-reviewed study in The Lancet confirms treatment efficacy in phase 3 trials.","label":"fiable"},
    {"text":"Conférence de presse : les mesures économiques annoncées officiellement.","label":"fiable"},
    {"text":"Researchers at MIT publish findings on renewable energy in Science journal.","label":"fiable"},
]


class FakeNewsDataset(Dataset):
    def __init__(self, samples: list[dict], tokenizer: PreTrainedTokenizer, max_length: int = 256):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        encoding = self.tokenizer(sample["text"], max_length=self.max_length,
                                  truncation=True, padding="max_length", return_tensors="pt")
        return {"input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": torch.tensor(LABEL2ID.get(sample["label"], 1), dtype=torch.long)}

    @classmethod
    def from_json(cls, path: Path, tokenizer, max_length: int = 256) -> "FakeNewsDataset":
        with open(path, encoding="utf-8") as f:
            samples = json.load(f)
        return cls(samples, tokenizer, max_length)

    @classmethod
    def from_example(cls, tokenizer, max_length: int = 256) -> "FakeNewsDataset":
        return cls(EXAMPLE_SAMPLES, tokenizer, max_length)
