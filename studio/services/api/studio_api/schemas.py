"""Request/response schemas for the versioned HTTP API."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel as PydanticModel
from pydantic import ConfigDict, Field, ValidationInfo, field_validator

Tags = Annotated[list[Annotated[str, Field(max_length=80)]], Field(max_length=50)]
MAX_RESERVATION_BYTES = 64 << 40


class BaseModel(PydanticModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    slug: str = Field(min_length=1, max_length=120, pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str | None = None


class MembershipCreate(BaseModel):
    subject: str = Field(min_length=1, max_length=300)
    role: Literal["viewer", "operator", "admin"] = "viewer"


class MembershipUpdate(BaseModel):
    role: Literal["viewer", "operator", "admin"]


class ImportRootCreate(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class ImportCreate(BaseModel):
    name: str = Field(min_length=1, max_length=300)
    kind_hint: str | None = None
    tags: Tags = Field(default_factory=list)
    mode: Literal["register", "copy", "remote", "upload", "lasagna_stream", "prepared_assets"] = "register"
    preparation_parameters: dict[str, Any] = Field(default_factory=dict)
    preparation_inputs: dict[str, str] = Field(default_factory=dict)
    source_path: str | None = None
    source_url: str | None = None
    upload_id: str | None = None
    acknowledge_metadata_only: bool = False
    stream_ct_revision_id: str | None = None
    stream_scroll: str | None = None
    stream_scan: str | None = None
    confirm_ct_binding: bool = False


class UploadInit(BaseModel):
    filename: str = Field(min_length=1, max_length=300)
    expected_bytes: int = Field(ge=0)
    expected_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class ResourcePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=300)
    tags: Tags | None = None


class RecipeValidateRequest(BaseModel):
    recipe_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)


class CoverageRequest(BaseModel):
    parameters: dict[str, Any] = Field(default_factory=dict)
    input_revisions: dict[str, str] = Field(default_factory=dict)


class PlanCreate(BaseModel):
    recipe_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    input_revisions: dict[str, str] = Field(default_factory=dict)


class RunCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    recipe_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    input_revisions: dict[str, str] = Field(default_factory=dict)
    plan_id: str | None = None
    experiment_id: str | None = None
    priority: int = Field(default=0, ge=-100, le=100)


class ActionCreate(BaseModel):
    action: Literal[
        "stop",
        "resume",
        "cancel",
        "force_kill",
        "retry",
        "requeue",
        "mark_terminated",
        "export",
        "clone",
        "stage",
    ]
    expected_revision: int
    payload: dict[str, Any] = Field(default_factory=dict)


class PinCreate(BaseModel):
    revision_id: str
    reason: str | None = None


class ReservationCreate(BaseModel):
    bytes: int = Field(gt=0, le=MAX_RESERVATION_BYTES)
    run_id: str | None = None
    ttl_seconds: int = Field(default=86400, ge=60, le=30 * 86400)


class RetentionRequest(BaseModel):
    grace_days: int | None = Field(default=None, ge=0, le=3650)
    include_cache: bool = False

    @field_validator("dry_run", mode="before", check_fields=False)
    @classmethod
    def require_boolean(cls, value):
        if type(value) is not bool:
            raise ValueError("dry_run must be a boolean")
        return value


class RetentionPreview(RetentionRequest):
    dry_run: Literal[True] = True


class RetentionApply(RetentionRequest):
    dry_run: Literal[False]


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    recipe_id: str
    base_parameters: dict[str, Any] = Field(default_factory=dict)
    sweep: dict[str, list[Any]] = Field(default_factory=dict)
    max_trials: int = Field(default=8, ge=1, le=64)
    budget_seconds: int | None = Field(default=None, ge=60)
    frozen_inputs: dict[str, str] = Field(default_factory=dict)
    evaluation: dict[str, Any] = Field(default_factory=dict)


class EvaluationCreate(BaseModel):
    method: str
    result: dict[str, Any] = Field(default_factory=dict)


class RuntimeProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    kind: Literal["cpu", "cuda", "build", "linux"] = "cpu"
    platform: str = "linux"
    python_executable: str | None = None
    cli_executable: str | None = None
    cuda: bool = False
    capabilities: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, context: Any) -> None:
        if self.kind == "cuda" and "cuda" not in self.model_fields_set:
            self.cuda = True

    @field_validator("cuda")
    @classmethod
    def consistent_backend(cls, value: bool, info: ValidationInfo) -> bool:
        if info.data.get("kind") == "cpu" and value:
            raise ValueError("A CPU profile cannot select CUDA")
        if info.data.get("kind") == "cuda" and not value:
            raise ValueError("A CUDA profile requires CUDA")
        return value


class WorkerRegister(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    token: str = Field(min_length=8)
    hostname: str | None = None
    capabilities: dict[str, Any] = Field(default_factory=dict)


class ArchiveCreate(BaseModel):
    path: str
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class RestoreCreate(BaseModel):
    target_root: Literal["scratch"] = "scratch"


class BookmarkCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    target_type: Literal["resource", "artifact", "run"]
    target_id: str
    view: dict[str, Any] = Field(default_factory=dict)


class ModelToolCreate(BaseModel):
    name: str
    kind: Literal["model", "tool", "compiler", "runtime"]
    version: str
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    path: str | None = None
    trust: Literal["PINNED", "ADMIN_APPROVED"] = "PINNED"
    capabilities: dict[str, Any] = Field(default_factory=dict)
