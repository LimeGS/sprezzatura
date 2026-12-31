"""Drop unused bundle_members, annotations, and credential_refs tables."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from studio_api.db import PortableJSON

revision = "20261231_drop_unused_tables"
down_revision = "20261111_import_roots"
branch_labels = None
depends_on = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing_tables = set(inspector.get_table_names())

    if "bundle_members" in existing_tables:
        existing_indexes = {idx["name"] for idx in inspector.get_indexes("bundle_members")}
        indexes_to_drop = [
            name
            for name in ("ix_bundle_members_member_revision_id", "ix_bundle_members_bundle_revision_id")
            if name in existing_indexes
        ]
        if indexes_to_drop:
            with op.batch_alter_table("bundle_members", schema=None) as batch_op:
                for index_name in indexes_to_drop:
                    batch_op.drop_index(batch_op.f(index_name))
        op.drop_table("bundle_members")

    if "annotations" in existing_tables:
        existing_indexes = {idx["name"] for idx in inspector.get_indexes("annotations")}
        if "ix_annotations_revision_id" in existing_indexes:
            with op.batch_alter_table("annotations", schema=None) as batch_op:
                batch_op.drop_index(batch_op.f("ix_annotations_revision_id"))
        op.drop_table("annotations")

    if "credential_refs" in existing_tables:
        existing_indexes = {idx["name"] for idx in inspector.get_indexes("credential_refs")}
        if "ix_credential_refs_project_id" in existing_indexes:
            with op.batch_alter_table("credential_refs", schema=None) as batch_op:
                batch_op.drop_index(batch_op.f("ix_credential_refs_project_id"))
        op.drop_table("credential_refs")


def downgrade() -> None:
    existing_tables = set(sa.inspect(op.get_bind()).get_table_names())

    if "credential_refs" not in existing_tables:
        op.create_table(
            "credential_refs",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("project_id", sa.String(length=36), nullable=True),
            sa.Column("name", sa.String(length=120), nullable=False),
            sa.Column("scheme", sa.String(length=40), nullable=False),
            sa.Column("secret_ref", sa.String(length=300), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        with op.batch_alter_table("credential_refs", schema=None) as batch_op:
            batch_op.create_index(batch_op.f("ix_credential_refs_project_id"), ["project_id"], unique=False)

    if "annotations" not in existing_tables:
        op.create_table(
            "annotations",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("revision_id", sa.String(length=36), nullable=False),
            sa.Column("kind", sa.String(length=60), nullable=False),
            sa.Column("body", PortableJSON(), nullable=False),
            sa.Column("created_by", sa.String(length=300), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["revision_id"], ["resource_revisions.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        with op.batch_alter_table("annotations", schema=None) as batch_op:
            batch_op.create_index(batch_op.f("ix_annotations_revision_id"), ["revision_id"], unique=False)

    if "bundle_members" not in existing_tables:
        op.create_table(
            "bundle_members",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("bundle_revision_id", sa.String(length=36), nullable=False),
            sa.Column("member_revision_id", sa.String(length=36), nullable=False),
            sa.Column("role", sa.String(length=60), nullable=False),
            sa.Column("relative_path", sa.Text(), nullable=True),
            sa.Column("sha256", sa.String(length=64), nullable=True),
            sa.ForeignKeyConstraint(["bundle_revision_id"], ["resource_revisions.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["member_revision_id"], ["resource_revisions.id"], ondelete="RESTRICT"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("bundle_revision_id", "member_revision_id", name="uq_bundle_member"),
        )
        with op.batch_alter_table("bundle_members", schema=None) as batch_op:
            batch_op.create_index(
                batch_op.f("ix_bundle_members_bundle_revision_id"), ["bundle_revision_id"], unique=False
            )
            batch_op.create_index(
                batch_op.f("ix_bundle_members_member_revision_id"), ["member_revision_id"], unique=False
            )
