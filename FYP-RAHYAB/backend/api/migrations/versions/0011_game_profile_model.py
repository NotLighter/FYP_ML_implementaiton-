"""Register the provisional RIASEC model that combines source-game profiles.

Revision ID: 0011
Revises: 0010
"""

from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        INSERT INTO model_version (id, kind, class_mode, artifact_uri, artifact_sha256, active)
        VALUES ('m1-game-profiles-2026.11.0', 'irt', 'matric',
                'code:backend/scoring/src/rahyaab_scoring/interests.py',
                'code-in-repo (pinned by each result''s input_hash)', false)
        ON CONFLICT (id) DO NOTHING
        """
    )


def downgrade() -> None:
    raise RuntimeError("Not reversible; restore from a backup instead.")
