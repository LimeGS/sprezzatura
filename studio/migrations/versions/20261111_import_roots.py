"""Project-scoped read-only import folder authorizations."""

import sqlalchemy as sa
from alembic import op

revision = "20261111_import_roots"
down_revision = "1e95682f688d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if "import_roots" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "import_roots",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("project_id", sa.String(36), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("created_by", sa.String(300), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("project_id", "path", name="uq_import_root_project_path"),
    )
    op.create_index("ix_import_roots_project_id", "import_roots", ["project_id"])


def downgrade() -> None:
    op.drop_table("import_roots")
