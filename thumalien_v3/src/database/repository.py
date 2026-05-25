"""src/database/repository.py — Repository Pattern pour toutes les entités."""
import logging
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from src.database.models import AnalysisModel, AnalysisSessionModel, EnergyReportModel, PostModel

logger = logging.getLogger(__name__)


class PostRepository:
    def __init__(self, session: Session):
        self.session = session

    def upsert(self, data: dict) -> PostModel:
        existing = self.session.execute(select(PostModel).where(PostModel.uri == data["uri"])).scalar_one_or_none()
        fields = {"uri":data.get("uri",""),"cid":data.get("cid"),"author_handle":data.get("author_handle",""),
                  "author_display":data.get("author_display_name"),"text_content":data.get("text",""),
                  "clean_text":data.get("clean_text"),"detected_lang":data.get("detected_lang"),
                  "token_count":data.get("token_count",0),"char_count":data.get("char_count",0),
                  "like_count":data.get("like_count",0),"repost_count":data.get("repost_count",0),
                  "reply_count":data.get("reply_count",0)}
        if existing:
            for k, v in fields.items(): setattr(existing, k, v)
            return existing
        post = PostModel(**fields)
        self.session.add(post)
        self.session.flush()
        return post

    def upsert_batch(self, posts: list[dict]) -> list[PostModel]:
        return [self.upsert(p) for p in posts]

    def mark_analyzed(self, post_id: int) -> None:
        post = self.session.get(PostModel, post_id)
        if post:
            post.is_analyzed = True

    def count(self, lang: str | None = None) -> int:
        q = select(func.count()).select_from(PostModel)
        if lang:
            q = q.where(PostModel.detected_lang == lang)
        return self.session.execute(q).scalar() or 0

    def get_recent(self, limit: int = 50) -> list[PostModel]:
        return list(self.session.execute(select(PostModel).order_by(PostModel.collected_at.desc()).limit(limit)).scalars())


class AnalysisRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, post_id: int, result: dict) -> AnalysisModel:
        a = AnalysisModel(
            post_id=post_id,
            credibility_label=result.get("label","douteux"),
            credibility_score=result.get("credibility_score",0.5),
            credibility_confidence=result.get("confidence"),
            scores_detail=result.get("scores"),
            dominant_emotion=result.get("emotion",{}).get("dominant_emotion"),
            emotion_confidence=result.get("emotion",{}).get("confidence"),
            emotion_scores=result.get("emotion",{}).get("scores"),
            vader_compound=result.get("emotion",{}).get("vader_compound"),
            is_high_arousal=result.get("emotion",{}).get("is_high_arousal",False),
            linguistic_risk_score=result.get("explanation",{}).get("linguistic_risk_score",0.0),
            fake_signals=result.get("explanation",{}).get("fake_signals",[]),
            credibility_signals=result.get("explanation",{}).get("credibility_signals",[]),
            explanation_summary=result.get("explanation",{}).get("summary"),
            top_tokens=result.get("explanation",{}).get("top_tokens",[]),
        )
        self.session.add(a)
        self.session.flush()
        return a

    def get_stats(self) -> dict:
        total = self.session.execute(select(func.count()).select_from(AnalysisModel)).scalar() or 0
        label_counts = dict(self.session.execute(
            select(AnalysisModel.credibility_label, func.count()).group_by(AnalysisModel.credibility_label)).all())
        avg_score = self.session.execute(select(func.avg(AnalysisModel.credibility_score))).scalar() or 0.0
        emo_dist = dict(self.session.execute(
            select(AnalysisModel.dominant_emotion, func.count())
            .where(AnalysisModel.dominant_emotion.isnot(None))
            .group_by(AnalysisModel.dominant_emotion).order_by(func.count().desc())).all())
        return {
            "total_analyzed": total, "label_distribution": label_counts,
            "avg_credibility_score": round(float(avg_score), 4),
            "emotion_distribution": emo_dist,
            "fake_count": label_counts.get("fake", 0),
            "douteux_count": label_counts.get("douteux", 0),
            "fiable_count": label_counts.get("fiable", 0),
        }

    def get_recent(self, limit: int = 200) -> list[AnalysisModel]:
        return list(self.session.execute(
            select(AnalysisModel).order_by(AnalysisModel.analyzed_at.desc()).limit(limit)).scalars())


class EnergyRepository:
    def __init__(self, session: Session):
        self.session = session

    def save_report(self, report: dict) -> None:
        for task in report.get("tasks", []):
            self.session.add(EnergyReportModel(
                task_name=task.get("task"), duration_seconds=task.get("duration_seconds",0.0),
                emissions_kg_co2=task.get("emissions_kg_co2",0.0),
                energy_kwh=task.get("energy_kwh",0.0), n_samples=task.get("n_samples",0),
            ))

    def get_all(self) -> list[EnergyReportModel]:
        return list(self.session.execute(select(EnergyReportModel).order_by(EnergyReportModel.recorded_at.desc())).scalars())


class SessionRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, data: dict) -> AnalysisSessionModel:
        s = AnalysisSessionModel(**data)
        self.session.add(s)
        self.session.flush()
        return s
