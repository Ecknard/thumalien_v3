"""src/database/models.py — Modèles SQLAlchemy ORM."""
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class PostModel(Base):
    __tablename__ = "posts"
    id             = Column(Integer, primary_key=True, autoincrement=True)
    uri            = Column(String(512), unique=True, nullable=False)
    cid            = Column(String(256))
    author_handle  = Column(String(128), nullable=False)
    author_display = Column(String(256))
    text_content   = Column(Text, nullable=False)
    clean_text     = Column(Text)
    detected_lang  = Column(String(8))
    token_count    = Column(Integer, default=0)
    char_count     = Column(Integer, default=0)
    created_at     = Column(DateTime(timezone=True))
    collected_at   = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    like_count     = Column(Integer, default=0)
    repost_count   = Column(Integer, default=0)
    reply_count    = Column(Integer, default=0)
    is_analyzed    = Column(Boolean, default=False)
    analyses = relationship("AnalysisModel", back_populates="post", cascade="all, delete-orphan")
    __table_args__ = (
        Index("idx_posts_author",   "author_handle"),
        Index("idx_posts_lang",     "detected_lang"),
        Index("idx_posts_analyzed", "is_analyzed"),
    )


class AnalysisModel(Base):
    __tablename__ = "analyses"
    id                     = Column(Integer, primary_key=True, autoincrement=True)
    post_id                = Column(Integer, ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    credibility_label      = Column(String(20), nullable=False)
    credibility_score      = Column(Float, nullable=False)
    credibility_confidence = Column(Float)
    scores_detail          = Column(JSON)
    dominant_emotion       = Column(String(30))
    emotion_confidence     = Column(Float)
    emotion_scores         = Column(JSON)
    vader_compound         = Column(Float)
    is_high_arousal        = Column(Boolean, default=False)
    linguistic_risk_score  = Column(Float, default=0.0)
    fake_signals           = Column(JSON)
    credibility_signals    = Column(JSON)
    explanation_summary    = Column(Text)
    top_tokens             = Column(JSON)
    analyzed_at            = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    post = relationship("PostModel", back_populates="analyses")
    __table_args__ = (
        Index("idx_analyses_label", "credibility_label"),
        Index("idx_analyses_score", "credibility_score"),
        Index("idx_analyses_post",  "post_id"),
    )


class EnergyReportModel(Base):
    __tablename__ = "energy_reports"
    id               = Column(Integer, primary_key=True, autoincrement=True)
    task_name        = Column(String(100))
    duration_seconds = Column(Float)
    emissions_kg_co2 = Column(Float, default=0.0)
    energy_kwh       = Column(Float, default=0.0)
    n_samples        = Column(Integer, default=0)
    recorded_at      = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AnalysisSessionModel(Base):
    __tablename__ = "analysis_sessions"
    id                  = Column(Integer, primary_key=True, autoincrement=True)
    query               = Column(String(200), nullable=False)
    lang                = Column(String(8))
    num_posts           = Column(Integer, default=0)
    num_fiable          = Column(Integer, default=0)
    num_douteux         = Column(Integer, default=0)
    num_fake            = Column(Integer, default=0)
    avg_credibility     = Column(Float, default=0.0)
    total_emissions_co2 = Column(Float, default=0.0)
    total_energy_kwh    = Column(Float, default=0.0)
    duration_seconds    = Column(Float, default=0.0)
    model_name          = Column(String(128))
    created_at          = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
