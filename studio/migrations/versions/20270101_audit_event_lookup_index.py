"""Add composite lookup index on audit_events(project_id, action, object_type, object_id)."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20270101_audit_event_lookup_index"
down_revision = "20261231_drop_unused_tables"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_audit_project_action_object"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "audit_events" not in set(inspector.get_table_names()):
        return
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("audit_events")}
    if INDEX_NAME not in existing_indexes:
        with op.batch_alter_table("audit_events", schema=None) as batch_op:
            batch_op.create_index(
                batch_op.f(INDEX_NAME),
                ["project_id", "action", "object_type", "object_id"],
                unique=False,
            )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "audit_events" not in set(inspector.get_table_names()):
        return
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("audit_events")}
    if INDEX_NAME in existing_indexes:
        with op.batch_alter_table("audit_events", schema=None) as batch_op:
            batch_op.drop_index(batch_op.f(INDEX_NAME))
