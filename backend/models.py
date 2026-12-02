"""
SQLAlchemy ORM models for the Adaptive Viva System.

Tables implemented:
  - questions       : one row per node in the question tree
  - answer_clusters : up to 5 semantic routing clusters per node
"""

import uuid
from sqlalchemy import (
    Column, Text, SmallInteger, Boolean, Integer,
    DateTime, ForeignKey, func, CheckConstraint
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector

from database import Base

# Must match the sentence-transformer model dimension
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2  →  384 dims


class Question(Base):
    __tablename__ = "questions"
    __table_args__ = (
        CheckConstraint("depth BETWEEN 0 AND 4", name="chk_depth_range"),
        CheckConstraint("difficulty IN ('easy','medium','hard')", name="chk_difficulty"),
        CheckConstraint("source IN ('seed','llm_generated')", name="chk_source"),
        CheckConstraint(
            "status IN ('active','pending_review','deprecated')",
            name="chk_status"
        ),
    )

    node_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    question_text = Column(Text, nullable=False)
    topic = Column(Text, nullable=False)
    depth = Column(SmallInteger, nullable=False)
    difficulty = Column(Text)
    is_root = Column(Boolean, nullable=False, default=False)
    source = Column(Text, nullable=False, default="seed")
    status = Column(Text, nullable=False, default="active")
    hit_count = Column(Integer, nullable=False, default=0)
    created_by = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_used_at = Column(DateTime(timezone=True), nullable=True)

    # Clusters that BELONG to this node (the outgoing edges from this question)
    clusters = relationship(
        "AnswerCluster",
        back_populates="question",
        foreign_keys="AnswerCluster.node_id",
        cascade="all, delete-orphan",
    )


class AnswerCluster(Base):
    __tablename__ = "answer_clusters"
    __table_args__ = (
        CheckConstraint("source IN ('seed','llm_generated')", name="chk_cluster_source"),
    )

    cluster_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    node_id = Column(
        UUID(as_uuid=True),
        ForeignKey("questions.node_id", ondelete="CASCADE"),
        nullable=False,
    )
    label = Column(Text, nullable=False)
    # Embedding of the *representative answer* for this semantic cluster.
    # When a student answers, we embed their text and compare cosine similarity
    # with all cluster embeddings for the current node.
    embedding = Column(Vector(EMBEDDING_DIM), nullable=False)
    # NULL means this is a leaf node (depth == 3) — no further question
    next_node_id = Column(
        UUID(as_uuid=True),
        ForeignKey("questions.node_id"),
        nullable=True,
    )
    hit_count = Column(Integer, nullable=False, default=0)
    source = Column(Text, nullable=False, default="seed")
    # Correct/partial/wrong for clusters created at runtime (Phase B — see
    # tree_writer.py). NULL for the 75 seeded clusters, which are classified by
    # backend/cluster_categories.py instead — see effective_category() there
    # for why this column doesn't replace that file.
    category = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Parent question that owns this cluster
    question = relationship(
        "Question",
        back_populates="clusters",
        foreign_keys=[node_id],
    )
    # Next question this cluster routes to
    next_question = relationship(
        "Question",
        foreign_keys=[next_node_id],
    )


class ClusterPhrasing(Base):
    """
    Phase B — an extra stored wording for an existing cluster, learned at
    runtime from a real student answer (see llm_classifier.py + tree_writer.py).

    A cluster's ORIGINAL wording lives on answer_clusters.label's matching
    seed.py entry (or, for an llm_generated cluster, wherever it was first
    created) and is the only one ever turned into an embedding — see the
    design log, section 07, for why. Rows here are text-only, read fresh by
    the cross-encoder at request time, same as seed.py's alt_phrasings.
    """
    __tablename__ = "cluster_phrasings"
    __table_args__ = (
        CheckConstraint("source IN ('seed','llm_generated')", name="chk_phrasing_source"),
    )

    phrasing_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    cluster_id = Column(
        UUID(as_uuid=True),
        ForeignKey("answer_clusters.cluster_id", ondelete="CASCADE"),
        nullable=False,
    )
    phrasing_text = Column(Text, nullable=False)
    source = Column(Text, nullable=False, default="llm_generated")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    cluster = relationship("AnswerCluster", foreign_keys=[cluster_id])
