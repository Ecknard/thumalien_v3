"""
src/pipeline.py — Orchestrateur principal Thumalien v2.
Étapes : Collecte → Prétraitement → Classification → Émotion → Explicabilité → DB → Monitoring
"""
import logging
import time
from config import get_settings
from src.collector.bluesky_client import BlueskyCollector
from src.database.connection import get_session, init_db
from src.database.repository import AnalysisRepository, EnergyRepository, PostRepository, SessionRepository
from src.explainability.explainer import PredictionExplainer
from src.models.emotion_analyzer import EmotionAnalyzer
from src.models.fake_news_detector import FakeNewsDetector
from src.monitoring.energy_tracker import EnergyTracker
from src.preprocessing.text_processor import preprocess_batch

logger = logging.getLogger(__name__)


class ThumalienPipeline:
    def __init__(self):
        self.settings = get_settings()
        self.tracker = EnergyTracker()
        self._detector: FakeNewsDetector | None = None
        self._emotion: EmotionAnalyzer | None = None
        self._explainer: PredictionExplainer | None = None

    @property
    def detector(self) -> FakeNewsDetector:
        if self._detector is None:
            self._detector = FakeNewsDetector()
        return self._detector

    @property
    def emotion_model(self) -> EmotionAnalyzer:
        if self._emotion is None:
            self._emotion = EmotionAnalyzer()
        return self._emotion

    @property
    def explainer(self) -> PredictionExplainer:
        if self._explainer is None:
            self._explainer = PredictionExplainer(model=self.detector.model, tokenizer=self.detector.tokenizer)
        return self._explainer

    def _step_collect(self, query, lang, limit, keywords) -> list[dict]:
        print(f"\n📡 ÉTAPE 1 — COLLECTE ({query!r}, lang={lang}, limit={limit})")
        collector = BlueskyCollector(handle=self.settings.bluesky_handle, password=self.settings.bluesky_password)
        posts: list[dict] = []
        with self.tracker.track("collection", n_samples=limit):
            if keywords:
                posts = collector.search_multi_keywords(keywords=[query]+keywords, lang=lang,
                                                        limit_per_keyword=max(limit//(len(keywords)+1),10))
            else:
                posts = collector.search_posts(query=query, lang=lang, limit=limit)
        print(f"   ✅ {len(posts)} posts collectés")
        return posts

    def _step_preprocess(self, posts: list[dict]) -> list[dict]:
        print(f"\n🧹 ÉTAPE 2 — PRÉTRAITEMENT ({len(posts)} posts)")
        with self.tracker.track("preprocessing", n_samples=len(posts)):
            processed = preprocess_batch(posts)
        print(f"   ✅ {len(processed)} posts traités")
        return processed

    def _step_classify(self, posts: list[dict]) -> list[dict]:
        print(f"\n🤖 ÉTAPE 3 — CLASSIFICATION ({len(posts)} posts)")
        texts = [p.get("clean_text") or p.get("text","") for p in posts]
        with self.tracker.track("classification", n_samples=len(texts)):
            results = self.detector.predict_batch(texts)
        counts = {}
        for post, r in zip(posts, results):
            post["credibility"] = r
            counts[r["label"]] = counts.get(r["label"],0)+1
        print(f"   ✅ {counts}")
        return posts

    def _step_emotion(self, posts: list[dict]) -> list[dict]:
        print(f"\n😊 ÉTAPE 4 — ANALYSE ÉMOTIONNELLE")
        texts = [p.get("clean_text") or p.get("text","") for p in posts]
        with self.tracker.track("emotion_analysis", n_samples=len(texts)):
            emos = self.emotion_model.analyze_batch(texts)
        for post, e in zip(posts, emos):
            post["emotion"] = e
        return posts

    def _step_explain(self, posts: list[dict]) -> list[dict]:
        print(f"\n🔍 ÉTAPE 5 — EXPLICABILITÉ")
        with self.tracker.track("explainability", n_samples=len(posts)):
            for post in posts:
                post["explanation"] = self.explainer.explain(
                    post.get("text",""), post.get("credibility",{}).get("credibility_score",0.5))
        return posts

    def _save_analyses(self, posts, post_models):
        uri_map = {m.uri: m for m in post_models}
        with get_session() as session:
            pr = PostRepository(session)
            ar = AnalysisRepository(session)
            for post in posts:
                pm = uri_map.get(post.get("uri",""))
                if not pm:
                    continue
                ar.create(pm.id, {**post.get("credibility",{}), "emotion":post.get("emotion",{}), "explanation":post.get("explanation",{})})
                pr.mark_analyzed(pm.id)

    def run(self, query: str, lang: str | None = None, limit: int | None = None,
            keywords: list[str] | None = None, skip_collect: bool = False,
            raw_posts: list[dict] | None = None) -> dict:
        settings = self.settings
        lang = lang or settings.default_lang
        limit = limit or settings.default_limit
        keywords = keywords or []
        start = time.time()

        print(f"\n{'═'*60}\n  🚀 PIPELINE THUMALIEN v2 — {query!r}\n{'═'*60}")
        init_db()

        if skip_collect and raw_posts:
            posts = raw_posts
        else:
            posts = self._step_collect(query, lang, limit, keywords)

        if not posts:
            print("⚠️  Aucun post collecté.")
            return {"query": query, "total_collected": 0, "posts": []}

        posts = self._step_preprocess(posts)

        with get_session() as session:
            post_models = PostRepository(session).upsert_batch(posts)

        posts = self._step_classify(posts)
        posts = self._step_emotion(posts)
        posts = self._step_explain(posts)
        self._save_analyses(posts, post_models)

        energy = self.tracker.get_summary()
        self.tracker.save_report()

        counts = {"fake":0,"douteux":0,"fiable":0}
        total_score = 0.0
        for p in posts:
            l = p.get("credibility",{}).get("label","douteux")
            counts[l] = counts.get(l,0)+1
            total_score += p.get("credibility",{}).get("credibility_score",0.5)

        stats = {
            "query": query, "total_collected": len(posts), "total_analyzed": len(posts),
            **{f"{k}_count":v for k,v in counts.items()},
            "avg_credibility_score": round(total_score/max(len(posts),1),4),
            "duration_seconds": round(time.time()-start,2),
            "emissions_kg_co2": energy["total_emissions_kg_co2"],
            "energy_kwh": energy.get("total_energy_kwh",0.0),
        }

        with get_session() as session:
            SessionRepository(session).create({
                "query":query,"lang":lang,"num_posts":len(posts),
                "num_fake":counts["fake"],"num_douteux":counts["douteux"],"num_fiable":counts["fiable"],
                "avg_credibility":stats["avg_credibility_score"],
                "total_emissions_co2":stats["emissions_kg_co2"],
                "total_energy_kwh":stats["energy_kwh"],
                "duration_seconds":stats["duration_seconds"],
                "model_name":str(self.detector.model_name),
            })

        print(f"\n{'═'*60}\n  ✅ TERMINÉ en {stats['duration_seconds']:.1f}s")
        print(f"  Fake:{counts['fake']} | Douteux:{counts['douteux']} | Fiable:{counts['fiable']}")
        print(f"  Score moyen : {stats['avg_credibility_score']:.1%} | CO₂ : {stats['emissions_kg_co2']:.6f} kg")
        print(f"{'═'*60}\n")

        return {**stats, "posts": posts}

    def analyze_single(self, text: str) -> dict:
        cred = self.detector.predict(text)
        emo  = self.emotion_model.analyze(text)
        expl = self.explainer.explain(text, cred["credibility_score"])
        return {"credibility": cred, "emotion": emo, "explanation": expl}
