"""
src/explainability/explainer.py
Explicabilité : attention weights + signaux linguistiques.
"""
import re
import logging
import numpy as np
import torch

logger = logging.getLogger(__name__)

FAKE_SIGNALS = {
    "urgence":          {"patterns":[r"\b(urgent|alerte|breaking|immédiat)\b"],"description":"Langage d'urgence artificielle","weight":0.8},
    "censure_anticipee":{"patterns":[r"partage[zr]? avant",r"share before",r"avant censur",r"before (deleted|removed)"],"description":"Appel à partager avant censure","weight":0.9},
    "complotisme":      {"patterns":[r"\b(complot|élites?|deep.?state|ils (cachent|mentent))\b"],"description":"Vocabulaire complotiste","weight":0.75},
    "ponctuation_excessive":{"patterns":[r"!{2,}",r"\?{2,}"],"description":"Ponctuation excessive","weight":0.6},
    "majuscules":       {"patterns":[r"\b[A-ZÀÁÂ]{4,}\b"],"description":"Majuscules excessives","weight":0.5},
    "source_vague":     {"patterns":[r"des experts? (disent|affirment)",r"(ils|on) vous (ment|cache)"],"description":"Source vague ou absente","weight":0.7},
}
CREDIBILITY_SIGNALS = {
    "source_citee": {"patterns":[r"selon (le|la)\s+\w+",r"publié dans",r"source\s*:"],"description":"Source explicitement citée","weight":-0.5},
    "nuance":       {"patterns":[r"\b(selon|apparemment|probablement|semble)\b"],"description":"Langage nuancé","weight":-0.3},
}


class PredictionExplainer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def _attention(self, text: str) -> list[dict]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(self.device)
        self.model.eval()
        try:
            with torch.no_grad():
                outputs = self.model(**inputs, output_attentions=True)
        except TypeError:
            return []
        if not outputs.attentions:
            return []
        attentions = torch.stack(outputs.attentions).mean(dim=(0,2))
        importances = attentions[0].mean(dim=0).cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        specials = {"[CLS]","[SEP]","<s>","</s>","<pad>","[PAD]"}
        words = [{"token":t.replace("▁","").replace("##",""),"importance":float(i)}
                 for t,i in zip(tokens,importances) if t not in specials]
        if words:
            mx = max(w["importance"] for w in words) or 1.0
            for w in words:
                w["importance_normalized"] = round(w["importance"]/mx, 4)
        words.sort(key=lambda x: x["importance"], reverse=True)
        return words[:10]

    def _detect_signals(self, text: str, signal_dict: dict) -> list[dict]:
        found = []
        tl = text.lower()
        for name, cfg in signal_dict.items():
            matches = []
            for pat in cfg["patterns"]:
                matches.extend(re.findall(pat, tl, re.IGNORECASE))
            if matches:
                found.append({"name":name,"description":cfg["description"],"weight":cfg["weight"],"matches":list(set(str(m) for m in matches[:3]))})
        return found

    def _summary(self, score: float, fake_sigs: list, cred_sigs: list) -> str:
        if score >= 0.75 and not fake_sigs:
            return "✅ Contenu fiable : langage factuel, sources potentiellement citées."
        elif score >= 0.6:
            return f"🟡 Globalement fiable.{' ' + str(len(fake_sigs)) + ' signal(s) suspect(s) détecté(s).' if fake_sigs else ''}"
        elif score >= 0.4:
            sigs = ", ".join(s["name"].replace("_"," ") for s in fake_sigs[:3]) or "style alarmiste"
            return f"🟠 Risque modéré. Signaux : {sigs}. Vérifiez avant de partager."
        else:
            sigs = ", ".join(s["name"].replace("_"," ") for s in fake_sigs[:3]) or "contenu non sourcé"
            return f"🔴 Fort risque de fake news ({score:.0%}). Signaux : {sigs}. Ne partagez pas sans vérification."

    def explain(self, text: str, credibility_score: float = 0.5) -> dict:
        top_tokens = self._attention(text)
        fake_sigs = self._detect_signals(text, FAKE_SIGNALS)
        cred_sigs = self._detect_signals(text, CREDIBILITY_SIGNALS)
        risk = sum(s["weight"] for s in fake_sigs) - sum(abs(s["weight"]) for s in cred_sigs)
        linguistic_risk = round(min(max(risk, 0.0), 1.0), 4)
        return {
            "top_tokens": top_tokens,
            "fake_signals": fake_sigs,
            "credibility_signals": cred_sigs,
            "linguistic_risk_score": linguistic_risk,
            "summary": self._summary(credibility_score, fake_sigs, cred_sigs),
            "top_reasons": [s["description"] for s in sorted(fake_sigs, key=lambda x: x["weight"], reverse=True)[:3]],
        }
