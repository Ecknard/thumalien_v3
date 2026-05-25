"""
src/preprocessing/text_processor.py
Pipeline NLP : nettoyage, tokenisation, lemmatisation FR/EN.
"""
import re
import logging
from functools import lru_cache
import spacy
from langdetect import detect, DetectorFactory

logger = logging.getLogger(__name__)
DetectorFactory.seed = 42

SPACY_MODELS = {"fr": "fr_core_news_sm", "en": "en_core_web_sm"}
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_MENTION = re.compile(r"@[\w.]+")
_RE_HASHTAG = re.compile(r"#(\w+)")
_RE_EMOJI = re.compile("[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]+", flags=re.UNICODE)
_RE_PUNCT = re.compile(r"([!?.]){2,}")
_RE_SPACE = re.compile(r"\s+")


@lru_cache(maxsize=4)
def get_nlp(lang: str = "fr"):
    model_name = SPACY_MODELS.get(lang, SPACY_MODELS["fr"])
    try:
        return spacy.load(model_name, disable=["ner", "parser"])
    except OSError:
        logger.warning("Modèle spaCy '%s' non trouvé. Lancez : python -m spacy download %s", model_name, model_name)
        raise


def clean_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = _RE_URL.sub("", text)
    text = _RE_MENTION.sub("", text)
    text = _RE_HASHTAG.sub(r"\1", text)
    text = _RE_EMOJI.sub("", text)
    text = _RE_PUNCT.sub(r"\1", text)
    text = _RE_SPACE.sub(" ", text).strip()
    return text.lower()


def tokenize(text: str, lang: str = "fr") -> list[str]:
    if not text.strip():
        return []
    nlp = get_nlp(lang)
    doc = nlp(text)
    return [t.lemma_ for t in doc if not t.is_stop and not t.is_punct and not t.is_space and len(t.text) > 1 and not t.like_num]


def preprocess_post(post: dict) -> dict:
    lang = post.get("detected_lang", "fr")
    if lang not in SPACY_MODELS:
        lang = "fr"
    raw = post.get("text", "")
    cleaned = clean_text(raw)
    try:
        tokens = tokenize(cleaned, lang=lang)
    except OSError:
        tokens = cleaned.split()
    return {**post, "clean_text": cleaned, "tokens": tokens, "detected_lang": lang,
            "token_count": len(tokens), "char_count": len(raw)}


def preprocess_batch(posts: list[dict], verbose: bool = True) -> list[dict]:
    processed = []
    skipped = 0
    for post in posts:
        result = preprocess_post(post)
        if result["token_count"] >= 2:
            processed.append(result)
        else:
            skipped += 1
    if verbose:
        logger.info("Prétraitement : %d/%d posts conservés (%d ignorés)", len(processed), len(posts), skipped)
    return processed
