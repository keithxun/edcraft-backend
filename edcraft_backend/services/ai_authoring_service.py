"""Business rules for owner-scoped AI authoring, review and generation."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from inspect import iscoroutinefunction
from typing import Any, cast
from uuid import UUID, uuid4

from edcraft_validator.application.authoring_api import AuthoringJobCommand
from edcraft_validator.application.authoring_contracts import (
    AuthoringResult,
    GenerationAttempt,
)
from edcraft_validator.application.template_workflow import TemplateApplication
from edcraft_validator.artifact_contracts import ValidatedTemplateArtifact
from edcraft_validator.domain_types import (
    DEFAULT_DISTRACTORS,
    MAX_DISTRACTORS,
    MIN_DISTRACTORS,
)
from edcraft_validator.domains.domain_contract import DomainModule
from edcraft_validator.domains.domain_modes import for_artifact
from edcraft_validator.domains.domain_registry import create_domain
from edcraft_validator.llm.judge_configuration import (
    JudgeSettings,
    load_judge_settings,
)
from edcraft_validator.validation.validation_contracts import GenerationWorkerUnavailable
from pydantic import BaseModel, ValidationError

from edcraft_backend.config.settings import (
    AuthoringProfileSettings,
    AuthoringSettings,
)
from edcraft_backend.exceptions import EdCraftBaseException
from edcraft_backend.executors.nomad_authoring import NomadAuthoringExecutor
from edcraft_backend.schemas.ai_authoring import (
    ApprovalRequest,
    ApprovalResponse,
    AuthoringCapabilitiesResponse,
    AuthoringJobStatusResponse,
    AuthoringJobSummary,
    AuthoringModelProfile,
    AuthoringRequestView,
    AuthoringReviewResponse,
    GeneratedQuestionsBatch,
    GenerateRequest,
    GenerationMetadata,
    JudgeCompatibilityRequest,
    JudgeCompatibilityResponse,
    JudgeDisplay,
    PreviewResponse,
    ReviewAttempt,
    ReviewCheck,
    ReviewFinding,
    ReviewTemplate,
    StoredReviewerApproval,
    SubmitAuthoringJobRequest,
    ValidationLimits,
)
from edcraft_backend.schemas.provider_connection import ProviderConnectionResponse
from edcraft_backend.services.ai_authoring_compatibility import JudgeCompatibilityProbe
from edcraft_backend.services.ai_authoring_dispatch import (
    AuthoringWorkerUnauthorized,
    DurableAuthoringLifecycle,
)
from edcraft_backend.services.ai_authoring_dispatch_store import DurableAuthoringStore
from edcraft_backend.services.ai_authoring_lifecycle import AuthoringLifecycle
from edcraft_backend.services.ai_authoring_runner import run_library_authoring_job
from edcraft_backend.services.ai_authoring_runtime import (
    AuthoringValidationError,
    JobExecutor,
    JobRuntime,
)
from edcraft_backend.services.ai_authoring_store import (
    ApprovalRecord,
    AuthoringConflict,
    AuthoringNotFound,
    AuthoringRequestRecord,
    AuthoringStorageUnavailable,
    AuthoringStore,
    EvidenceRequirement,
    StoredJob,
    requires_wording_review,
)
from edcraft_backend.services.ai_domains import LIBRARY_REVISION, enabled_domains, supports_domain
from edcraft_backend.services.provider_endpoint import ResolvedConnection

ApprovalView = StoredReviewerApproval

logger = logging.getLogger(__name__)

MAX_FINDING_TEXT = 2_000

# Cancelled requests can leave a subprocess running until its deadline. Limit
# running expansion work here so cancellation cannot free a slot prematurely.
_EXPANSION_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="authoring-expansion")

# Allow the API to reply before the client's 30-second timeout.
_EXPANSION_TIMEOUT_SECONDS = 28.0
_BATCH_TIMEOUT_DETAIL = "Question generation exceeded the server time limit. Try a smaller batch."


class AuthoringGenerationUnavailable(EdCraftBaseException):
    """The server could not complete question generation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, 503)


class AiAuthoringService:
    """Apply authoring, review and generation rules over durable storage."""

    def __init__(
        self,
        settings: AuthoringSettings,
        *,
        store: AuthoringStore | DurableAuthoringStore | None = None,
        executor: JobExecutor | None = None,
        nomad: NomadAuthoringExecutor | None = None,
    ) -> None:
        self.settings = settings
        self.store = store if store is not None else DurableAuthoringStore()
        self._executor: JobExecutor = executor or run_library_authoring_job
        self._judge_probe = JudgeCompatibilityProbe()
        self.lifecycle: AuthoringLifecycle | DurableAuthoringLifecycle = (
            DurableAuthoringLifecycle(self.store, settings, self._executor, nomad=nomad)
            if isinstance(self.store, DurableAuthoringStore)
            else AuthoringLifecycle(self.store, settings)
        )

    def worker_lifecycle(self) -> DurableAuthoringLifecycle:
        if not isinstance(self.lifecycle, DurableAuthoringLifecycle):
            raise AuthoringWorkerUnauthorized()
        return self.lifecycle

    async def startup(self) -> None:
        """Prepare storage, reconcile interruptions and bind the lifecycle."""
        await self.lifecycle.start()

    async def shutdown(self, timeout: float | None = None) -> None:
        """Allow admitted work a bounded chance to finish before process exit."""
        await self.lifecycle.shutdown(
            self.settings.shutdown_timeout_seconds if timeout is None else timeout
        )

    def _configured_judge(self) -> JudgeSettings | None:
        """Use a deployment relevance override only when it names a model."""
        if not os.environ.get("EDCRAFT_JUDGE_MODEL", "").strip():
            return None
        try:
            return load_judge_settings()
        except (ValueError, ValidationError):
            logger.warning("Configured advisory judge settings are invalid")
            return None

    async def capabilities(
        self, connections: list[ProviderConnectionResponse] | None = None
    ) -> AuthoringCapabilitiesResponse:
        """Return safe server profiles plus the caller's own connections."""
        profiles = [
            AuthoringModelProfile(
                id=profile.id,
                label=profile.label,
                provider=profile.provider,
                model=profile.model,
            )
            for profile in self.settings.model_profiles
        ]
        configured = self._configured_judge()
        judge = (
            JudgeDisplay(
                label=f"{configured.provider} · {configured.model}",
                provider=configured.provider,
                model=configured.model,
            )
            if configured is not None
            else None
        )
        domains = enabled_domains()
        syllabus_prompts = {}
        for name in domains:
            prompts = getattr(create_domain(name), "syllabus_prompts", None)
            if prompts:
                syllabus_prompts[name] = prompts()
        return AuthoringCapabilitiesResponse(
            enabled_domains=list(domains),
            syllabus_prompts=syllabus_prompts,
            difficulty_labels=["easy", "medium", "hard"],
            model_profiles=profiles,
            # Disabled connections stay visible in settings but cannot write questions.
            connections=[item for item in (connections or []) if item.enabled],
            judge=judge,
            max_quantity=min(self.settings.max_quantity, 50),
            min_distractors=MIN_DISTRACTORS,
            max_distractors=MAX_DISTRACTORS,
            default_distractors=DEFAULT_DISTRACTORS,
        )

    def _prepare_runtime(
        self,
        request: JudgeCompatibilityRequest,
        *,
        author_connection: ResolvedConnection | None = None,
        difficulty_connection: ResolvedConnection | None = None,
        relevance_connection: ResolvedConnection | None = None,
    ) -> JobRuntime:
        configured_judge = self._configured_judge()
        return JobRuntime.prepare(
            request,
            profile_lookup=self._profile,
            executor=self._executor,
            author_connection=author_connection,
            difficulty_connection=difficulty_connection,
            relevance_connection=relevance_connection,
            judge_default=(
                ResolvedConnection.for_judge(
                    provider=configured_judge.provider, model=configured_judge.model
                )
                if configured_judge is not None
                else None
            ),
        )

    async def _apply_judge_compatibility(self, runtime: JobRuntime) -> JudgeCompatibilityResponse:
        fallback = ResolvedConnection.for_judge(
            provider=self.settings.decision_fallback_provider,
            model=self.settings.decision_fallback_model,
        )
        difficulty, relevance = await asyncio.gather(
            self._judge_probe.resolve("difficulty", runtime.difficulty, fallback),
            self._judge_probe.resolve("relevance", runtime.relevance, fallback),
        )
        runtime.decision_fallback = fallback
        if difficulty.status == "fallback":
            runtime.difficulty = fallback
        if relevance.status == "fallback":
            runtime.relevance = fallback
        return JudgeCompatibilityResponse(difficulty=difficulty, relevance=relevance)

    async def judge_compatibility(
        self,
        request: JudgeCompatibilityRequest,
        *,
        author_connection: ResolvedConnection | None = None,
        difficulty_connection: ResolvedConnection | None = None,
        relevance_connection: ResolvedConnection | None = None,
    ) -> JudgeCompatibilityResponse:
        """Check the same resolved roles a new job would use."""
        runtime = self._prepare_runtime(
            request,
            author_connection=author_connection,
            difficulty_connection=difficulty_connection,
            relevance_connection=relevance_connection,
        )
        return await self._apply_judge_compatibility(runtime)

    async def submit(
        self,
        owner_id: UUID,
        request: SubmitAuthoringJobRequest,
        *,
        author_connection: ResolvedConnection | None = None,
        difficulty_connection: ResolvedConnection | None = None,
        relevance_connection: ResolvedConnection | None = None,
    ) -> StoredJob:
        """Admit and persist one queued authoring job."""
        domain_request = _domain_request(request)
        runtime = self._prepare_runtime(
            request,
            author_connection=author_connection,
            difficulty_connection=difficulty_connection,
            relevance_connection=relevance_connection,
        )
        await self._apply_judge_compatibility(runtime)
        author = runtime.author
        provider = author.selection.provider
        model = author.model
        connection_id = request.connection_id
        profile_id = request.model_profile if connection_id is None else None

        job_id = uuid4()
        now = _now()
        command = AuthoringJobCommand(
            job_id=job_id,
            domain=request.domain,
            author=author.selection,
            request=domain_request.model_dump(mode="json"),
        )
        job = StoredJob(
            job_id=job_id,
            owner_id=owner_id,
            request=AuthoringRequestRecord(
                prompt=request.prompt,
                materials=request.materials,
                difficulty=request.difficulty,
                num_distractors=request.num_distractors,
                domain=request.domain,
                model_profile=profile_id,
                connection_id=connection_id,
                model=model,
                judges=request.judges,
            ),
            provider=provider,
            model=model,
            connection_id=connection_id,
            library_revision=LIBRARY_REVISION,
            state="queued",
            created_at=now,
            updated_at=now,
        )
        return await self.lifecycle.submit(job, command, runtime)

    async def list_jobs(self, owner_id: UUID) -> list[StoredJob]:
        return await self._call_store(self.store.list_jobs, owner_id)

    async def get_job(self, owner_id: UUID, job_id: UUID) -> StoredJob:
        return await self._call_store(self.store.get_owned_job, job_id, owner_id)

    @staticmethod
    async def _call_store[**P, T](
        method: Callable[P, T | Awaitable[T]], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        if iscoroutinefunction(method):
            return await cast(Callable[P, Awaitable[T]], method)(*args, **kwargs)
        return await asyncio.to_thread(cast(Callable[P, T], method), *args, **kwargs)

    async def wait_for_idle(self) -> None:
        """Expose deterministic completion to focused tests."""
        await self.lifecycle.wait_for_idle()

    async def review(self, owner_id: UUID, job_id: UUID) -> AuthoringReviewResponse:
        """Return sanitized evidence sufficient for an educator decision."""
        job = await self.get_job(owner_id, job_id)
        read_only = not supports_domain(job.request.domain)
        report: AuthoringResult | None = None
        artifact: ValidatedTemplateArtifact | None = None
        if job.artifact_sha256 and job.artifact_id:
            evidence = await self._call_store(
                self.store.read_evidence,
                job_id,
                owner_id=owner_id,
                requirement=EvidenceRequirement.REVIEW,
            )
            job = evidence.job
            report = evidence.report
            artifact = evidence.artifact
        elif job.state in {"completed", "failed"}:
            try:
                report = await self._call_store(self.store.read_report, job_id, owner_id=owner_id)
            except AuthoringConflict:
                report = None

        attempts = [
            self._project_attempt(attempt) for attempt in (report.attempts if report else [])
        ]
        checks = attempts[-1].checks if attempts else []
        candidate = attempts[-1].candidate if attempts else None
        review_warnings: list[str] = []
        template = None
        limits = None
        if artifact is not None and read_only:
            template = _stored_template_view(artifact)
            with suppress(ValidationError):
                limits = _limits(_candidate(getattr(artifact, "validation", None)))
        elif artifact is not None:
            domain = _require_domain(job.request.domain)
            review = for_artifact(domain, artifact).review_view(artifact)
            template = ReviewTemplate(
                template_id=review.template_id,
                candidate=review.candidate,
                case_previews=review.case_previews,
                language=review.language,
            )
            limits = _limits(review.limits)
            review_warnings = review.warnings
        summary = job.result
        return AuthoringReviewResponse(
            job_id=job.job_id,
            state=job.state,
            domain=job.request.domain,
            read_only=read_only,
            artifact_id=job.artifact_id,
            artifact_sha256=job.artifact_sha256,
            library_revision=job.library_revision,
            request=AuthoringRequestView.model_validate(job.request.model_dump()),
            requires_wording_review=not read_only and requires_wording_review(artifact),
            template=template,
            checks=checks,
            attempts=attempts,
            fixed_plan=list(report.fixed_plan) if report else [],
            validation_limits=limits,
            candidate=candidate,
            candidate_is_historical_attempt=candidate is not None,
            difficulty=summary.difficulty if summary else None,
            relevance=summary.relevance if summary else None,
            warnings=list(
                dict.fromkeys(
                    [*(summary.warnings if summary else []), *review_warnings]
                )
            ),
            approval=self._approval_view(job.approval),
            error=job.error or (summary.error if summary else None),
        )

    async def preview(self, owner_id: UUID, job_id: UUID, seed: int) -> PreviewResponse:
        """Generate one deterministic draft locally without model or MCP calls."""
        evidence = await self._call_store(
            self.store.read_evidence,
            job_id,
            owner_id=owner_id,
            requirement=EvidenceRequirement.REUSABLE,
        )
        job = evidence.job
        try:
            async with asyncio.timeout(_EXPANSION_TIMEOUT_SECONDS):
                question = await asyncio.get_running_loop().run_in_executor(
                    _EXPANSION_EXECUTOR,
                    self._generate,
                    evidence.artifact,
                    _require_domain(job.request.domain),
                    seed,
                )
        except TimeoutError as exc:
            raise AuthoringGenerationUnavailable(
                "The question checker did not respond in time. Try again shortly."
            ) from exc
        if job.artifact_id is None or job.artifact_sha256 is None:
            raise AuthoringConflict("The validated artifact is unavailable.")
        return PreviewResponse(
            job_id=job.job_id,
            domain=job.request.domain,
            artifact_id=job.artifact_id,
            artifact_sha256=job.artifact_sha256,
            seed=seed,
            question=question,
        )

    async def decide(
        self,
        owner_id: UUID,
        job_id: UUID,
        request: ApprovalRequest,
    ) -> ApprovalResponse:
        """Persist the current decision when the exact artifact is usable."""
        evidence = await self._call_store(
            self.store.read_evidence,
            job_id,
            owner_id=owner_id,
            requirement=EvidenceRequirement.REUSABLE,
            expected_artifact_sha256=request.artifact_sha256,
        )
        needs_wording_confirmation = request.decision == "approved" and requires_wording_review(
            evidence.artifact
        )
        if needs_wording_confirmation and not request.wording_reviewed:
            raise AuthoringValidationError("Review the question wording before approving.")
        approval = ApprovalRecord(
            decision=request.decision,
            artifact_sha256=request.artifact_sha256,
            reviewer_id=owner_id,
            reviewer=str(owner_id),
            note=request.note,
            decided_at=_now(),
            wording_reviewed=needs_wording_confirmation,
        )
        updated = await self._call_store(self.store.save_approval, job_id, approval)
        view = self._approval_view(updated.approval)
        if view is None:
            raise AuthoringConflict("The approval decision could not be saved.")
        return ApprovalResponse(job_id=job_id, **view.model_dump())

    async def generate(
        self,
        owner_id: UUID,
        job_id: UUID,
        request: GenerateRequest,
    ) -> GeneratedQuestionsBatch:
        """Expand an approved artifact across consecutive deterministic seeds."""
        limit = min(self.settings.max_quantity, 50)
        if request.quantity > limit:
            raise AuthoringValidationError(f"Quantity must be at most {limit} for this server.")
        evidence = await self._call_store(
            self.store.read_evidence,
            job_id,
            owner_id=owner_id,
            requirement=EvidenceRequirement.APPROVED,
            expected_artifact_sha256=request.artifact_sha256,
        )
        job = evidence.job
        questions, warnings = await self._generate_batch(
            evidence.artifact,
            _require_domain(job.request.domain),
            request.seed,
            request.quantity,
        )
        fingerprints = {
            json.dumps(_without_seed(question), sort_keys=True) for question in questions
        }
        distinct_count = len(fingerprints)
        duplicates = len(questions) - distinct_count
        if duplicates:
            warnings.append(
                f"{duplicates} duplicate question(s) came from a finite parameter "
                "domain; every retained instance still has a distinct seed."
            )
        if job.artifact_id is None or job.artifact_sha256 is None:
            raise AuthoringConflict("The validated artifact is unavailable.")
        if evidence.approval is None:
            raise AuthoringConflict(
                "The exact artifact must remain approved while generating questions."
            )
        created_at = _now()
        await self._call_store(
            self.store.save_generation,
            job.job_id,
            GenerationMetadata(
                artifact_sha256=job.artifact_sha256,
                base_seed=request.seed,
                requested_quantity=request.quantity,
                actual_quantity=len(questions),
                distinct_count=distinct_count,
                duplicates=duplicates,
                warnings=warnings,
                created_at=created_at,
            ),
            owner_id=owner_id,
            expected_approval=evidence.approval,
        )
        return GeneratedQuestionsBatch(
            job_id=job.job_id,
            domain=job.request.domain,
            artifact_id=job.artifact_id,
            artifact_sha256=job.artifact_sha256,
            base_seed=request.seed,
            requested_quantity=request.quantity,
            actual_quantity=len(questions),
            distinct_count=distinct_count,
            duplicates=duplicates,
            questions=questions,
            warnings=warnings,
        )

    def job_status(self, job: StoredJob) -> AuthoringJobStatusResponse:
        return AuthoringJobStatusResponse(
            job_id=job.job_id,
            state=job.state,
            read_only=not supports_domain(job.request.domain),
            progress=job.progress,
            result=job.result,
            error=job.error,
            created_at=job.created_at,
            started_at=job.started_at,
            approval=self._approval_view(job.approval),
            last_generation=job.last_generation,
        )

    def job_summary(self, job: StoredJob) -> AuthoringJobSummary:
        return AuthoringJobSummary(
            job_id=job.job_id,
            domain=job.request.domain,
            state=job.state,
            read_only=not supports_domain(job.request.domain),
            result_status=job.result.status if job.result is not None else None,
            created_at=job.created_at,
            started_at=job.started_at,
            prompt_preview=_truncate(job.request.prompt, 160),
            difficulty=job.request.difficulty,
            approval=self._approval_view(job.approval),
        )

    def _profile(self, profile_id: str) -> AuthoringProfileSettings:
        for profile in self.settings.model_profiles:
            if profile.id == profile_id:
                return profile
        raise AuthoringValidationError("Unknown model profile.")

    @staticmethod
    def _generate_raw(
        artifact: ValidatedTemplateArtifact, domain: DomainModule, seed: int
    ) -> dict[str, Any]:
        domain = for_artifact(domain, artifact)
        try:
            result = TemplateApplication().generate_question(artifact, domain=domain, seed=seed)
        except GenerationWorkerUnavailable as exc:
            raise AuthoringGenerationUnavailable(
                "The question checker is unavailable. Try again shortly."
            ) from exc
        question = domain.question_model.model_validate(result)
        return cast(dict[str, Any], question.model_dump(mode="json"))

    @classmethod
    def _generate(
        cls, artifact: ValidatedTemplateArtifact, domain: DomainModule, seed: int
    ) -> dict[str, Any]:
        try:
            selected = for_artifact(domain, artifact)
            preview = getattr(selected, "preview_question", None)
            if preview is not None:
                model = getattr(selected, "preview_question_model", selected.question_model)
                result = preview(artifact, seed=seed)
                data = result.model_dump() if isinstance(result, BaseModel) else result
                question = model.model_validate(data)
                payload = cast(dict[str, Any], question.model_dump(mode="json"))
                if requires_wording_review(artifact) and not payload.get("calculation_review"):
                    raise ValueError("A wording review preview requires a checked calculation.")
                return payload
            return cls._generate_raw(artifact, selected, seed)
        except GenerationWorkerUnavailable as exc:
            raise AuthoringGenerationUnavailable(
                "The question checker is unavailable. Try again shortly."
            ) from exc
        except (ValidationError, ValueError) as exc:
            raise AuthoringConflict(
                "The artifact could not produce a question for this seed."
            ) from exc

    @classmethod
    async def _generate_batch(
        cls,
        artifact: ValidatedTemplateArtifact,
        domain: DomainModule,
        base_seed: int,
        quantity: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        questions: list[dict[str, Any]] = []
        warnings: list[str] = []
        completed_seeds = 0
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.timeout(_EXPANSION_TIMEOUT_SECONDS):
                for seed in range(base_seed, base_seed + quantity):
                    try:
                        question = await loop.run_in_executor(
                            _EXPANSION_EXECUTOR, cls._generate_raw, artifact, domain, seed
                        )
                    except (ValidationError, ValueError):
                        warnings.append(
                            f"Seed {seed} did not produce a usable question from the "
                            "finite template domain."
                        )
                    else:
                        questions.append(question)
                    completed_seeds += 1
        except TimeoutError as exc:
            if not questions:
                raise AuthoringGenerationUnavailable(_BATCH_TIMEOUT_DETAIL) from exc
            warnings.append(
                f"The batch reached the server time limit after {completed_seeds} of "
                f"{quantity} seeds. Try a smaller batch for the remaining seeds."
            )
        return questions, warnings

    @staticmethod
    def _project_attempt(attempt: GenerationAttempt) -> ReviewAttempt:
        return ReviewAttempt(
            number=attempt.number,
            candidate=_candidate(attempt.candidate),
            pending=list(attempt.pending),
            complete=attempt.complete,
            passed=attempt.passed,
            checks=[_project_check(execution) for execution in attempt.executions],
        )

    @staticmethod
    def _approval_view(approval: ApprovalRecord | None) -> ApprovalView | None:
        if approval is None:
            return None
        return ApprovalView(
            decision=approval.decision,
            artifact_sha256=approval.artifact_sha256,
            reviewer=approval.reviewer,
            note=approval.note,
            decided_at=approval.decided_at,
            wording_reviewed=approval.wording_reviewed,
        )


def _project_check(execution: Any) -> ReviewCheck:
    evidence = execution.evidence
    if evidence is not None:
        status = evidence.status
        findings = [
            ReviewFinding(
                code=finding.code,
                message=_truncate(finding.message, MAX_FINDING_TEXT),
                field=finding.field,
            )
            for finding in evidence.findings
        ]
        advisory = execution.advisory or evidence.details.get("advisory") is True
    else:
        status = "error" if execution.error is not None else "skipped"
        findings = []
        advisory = bool(execution.advisory)
    return ReviewCheck(
        tool=execution.tool,
        status=status,
        advisory=advisory,
        findings=findings,
        error="Check did not complete." if execution.error is not None else None,
    )


def _domain_request(request: SubmitAuthoringJobRequest) -> Any:
    """Validate the portable request fields through the selected domain."""
    if not supports_domain(request.domain):
        raise AuthoringValidationError("The selected subject is unavailable for authoring.")
    try:
        domain = create_domain(request.domain)
        return domain.request_model.model_validate(
            {
                "prompt": request.prompt,
                **({"materials": request.materials.model_dump()} if request.materials else {}),
                "difficulty": request.difficulty,
                "num_distractors": request.num_distractors,
            }
        )
    except (ValidationError, ValueError) as exc:
        raise AuthoringValidationError("The request does not satisfy the selected domain.") from exc


def _require_domain(name: str) -> DomainModule:
    try:
        return create_domain(name)
    except ValueError as exc:
        raise AuthoringConflict("The domain for this authoring job is not available.") from exc


def _stored_template_view(artifact: ValidatedTemplateArtifact) -> ReviewTemplate | None:
    """Read the saved candidate without loading an unavailable subject checker."""
    candidate = _candidate(getattr(artifact, "template", None))
    if candidate is None:
        return None
    template_id = candidate.get("template_id")
    if not isinstance(template_id, str):
        return None
    return ReviewTemplate(template_id=template_id, candidate=candidate)


_LIMIT_FIELDS = (
    "examples_checked",
    "execution_calls",
    "max_examples",
    "max_execution_calls",
    "timeout_seconds",
    "whole_domain",
    "declared_domain_size",
)


def _limits(recorded: dict[str, Any] | None) -> ValidationLimits | None:
    """Project the domain-owned validation summary into the response shape."""
    if recorded is None:
        return None
    if not {"validator_version", "checking_mode", "seed"} <= recorded.keys():
        return None
    return ValidationLimits(
        validator_version=recorded["validator_version"],
        checking_mode=recorded["checking_mode"],
        seed=recorded["seed"],
        **{field: recorded.get(field) for field in _LIMIT_FIELDS},
    )


def _candidate(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    dump = getattr(value, "model_dump", None)
    if dump is None:
        return None
    try:
        return cast(dict[str, Any], dump(mode="json"))
    except (TypeError, ValueError):
        return None


def _without_seed(question: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in question.items() if key != "seed"}


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "...<truncated>"


def _now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "AiAuthoringService",
    "AuthoringNotFound",
    "AuthoringStorageUnavailable",
    "AuthoringValidationError",
    "LIBRARY_REVISION",
]
