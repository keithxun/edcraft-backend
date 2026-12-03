"""End-to-end owner, review, approval, digest and generation API tests."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from edcraft_validator.application.authoring_api import (
    AuthoringJobCommand,
    AuthoringJobRecord,
    run_authoring_job_sync,
)
from edcraft_validator.application.authoring_contracts import AuthoringProgress
from edcraft_validator.application.template_workflow import TemplateApplication
from edcraft_validator.domains.chemistry.authored_tasks import AtomCountTask
from edcraft_validator.domains.domain_registry import register_domain, unregister_domain
from edcraft_validator.domains.math.math_schemas import MathQuestionInstance
from edcraft_validator.domains.physics.authored_tasks import QuantitativeTask
from edcraft_validator.llm.llm_contracts import (
    PlannedGenerationResponse,
    StructuredGenerationRequest,
)
from edcraft_validator.validation.validation_contracts import GenerationWorkerUnavailable
from httpx import ASGITransport, AsyncClient

from edcraft_backend.config.settings import (
    AuthoringProfileSettings,
    AuthoringSettings,
)
from edcraft_backend.dependencies import (
    get_ai_authoring_service,
    get_current_user,
    get_provider_connection_service,
)
from edcraft_backend.main import app
from edcraft_backend.schemas.ai_authoring import (
    ApprovalRequest,
    GenerateRequest,
    SubmitAuthoringJobRequest,
)
from edcraft_backend.services import ai_authoring_service
from edcraft_backend.services.ai_authoring_lifecycle import AdmissionLease
from edcraft_backend.services.ai_authoring_service import AiAuthoringService
from edcraft_backend.services.ai_authoring_store import (
    ApprovalRecord,
    AuthoringRequestRecord,
    AuthoringStore,
    StoredJob,
)
from edcraft_backend.services.ai_domains import ENABLED_DOMAINS_ENV
from tests.ai_authoring_helpers import (
    StaticExecutor,
    StubDomain,
    StubQuestion,
    StubValidatedTemplate,
    make_checked_report,
    make_math_checked_report,
    make_needs_review_report,
    make_stub_checked_report,
    run_scripted_math_pipeline,
    run_scripted_pipeline,
)

pytestmark = pytest.mark.usefixtures("offline_judge_probes")

PROFILE = AuthoringProfileSettings(
    id="test-profile",
    label="Test author",
    provider="stub",
    model="stub-model",
)


@dataclass
class FakeUser:
    id: UUID


@dataclass
class AuthoringHarness:
    client: AsyncClient
    service: AiAuthoringService
    user: FakeUser
    executor: Any

    @property
    def store(self) -> AuthoringStore:
        assert isinstance(self.service.store, AuthoringStore)
        return self.service.store


class NoConnections:
    """Connection service stub for authoring tests without a database."""

    async def list_connections(self, owner_id: UUID) -> list[Any]:
        return []


@asynccontextmanager
async def env_for(
    tmp_path: Path,
    executor: Any,
    *,
    max_active_jobs: int = 1,
    max_active_jobs_per_user: int = 5,
    max_inflight_jobs_per_user: int = 10,
    max_queue: int = 10,
    max_quantity: int = 50,
    job_timeout_seconds: float = 1800.0,
) -> AsyncGenerator[AuthoringHarness, None]:
    settings = AuthoringSettings(
        storage_dir=tmp_path / "authoring",
        model_profiles=[PROFILE],
        max_active_jobs=max_active_jobs,
        max_active_jobs_per_user=max_active_jobs_per_user,
        max_inflight_jobs_per_user=max_inflight_jobs_per_user,
        max_queue=max_queue,
        max_quantity=max_quantity,
        shutdown_timeout_seconds=1.0,
        job_timeout_seconds=job_timeout_seconds,
    )
    service = AiAuthoringService(settings, store=AuthoringStore(settings), executor=executor)
    await service.startup()
    user = FakeUser(uuid4())

    def current_user() -> FakeUser:
        return user

    def authoring_service() -> AiAuthoringService:
        return service

    app.dependency_overrides[get_ai_authoring_service] = authoring_service
    app.dependency_overrides[get_current_user] = current_user
    app.dependency_overrides[get_provider_connection_service] = NoConnections
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield AuthoringHarness(client=client, service=service, user=user, executor=executor)
    finally:
        app.dependency_overrides.clear()
        await service.wait_for_idle()
        await service.shutdown(0.5)


@pytest_asyncio.fixture
async def checked_env(tmp_path: Path) -> AsyncGenerator[AuthoringHarness, None]:
    async with env_for(
        tmp_path, StaticExecutor(lambda command: make_checked_report(command))
    ) as env:
        yield env


@pytest.fixture
def stub_domain(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Register and enable an out-of-tree domain for exactly one test."""
    monkeypatch.setenv(ENABLED_DOMAINS_ENV, "code,math,stub")
    register_domain("stub", StubDomain)
    try:
        yield "stub"
    finally:
        unregister_domain("stub")


def payload(**overrides: Any) -> dict[str, Any]:
    value: dict[str, Any] = {
        "domain": "code",
        "prompt": "Create an arithmetic tracing question",
        "difficulty": "easy",
        "num_distractors": 3,
        "model_profile": "test-profile",
    }
    value.update(overrides)
    return value


async def submit(env: AuthoringHarness, **overrides: Any) -> UUID:
    response = await env.client.post("/ai-authoring/jobs", json=payload(**overrides))
    assert response.status_code == 202, response.text
    return UUID(response.json()["job_id"])


async def complete_job(env: AuthoringHarness, **overrides: Any) -> UUID:
    job_id = await submit(env, **overrides)
    await env.service.wait_for_idle()
    response = await env.client.get(f"/ai-authoring/jobs/{job_id}")
    assert response.status_code == 200, response.text
    assert response.json()["state"] == "completed", response.text
    return job_id


async def review(env: AuthoringHarness, job_id: UUID) -> dict[str, Any]:
    response = await env.client.get(f"/ai-authoring/jobs/{job_id}/review")
    assert response.status_code == 200, response.text
    return response.json()


async def approve(env: AuthoringHarness, job_id: UUID, digest: str) -> Any:
    return await env.client.post(
        f"/ai-authoring/jobs/{job_id}/approval",
        json={"artifact_sha256": digest, "decision": "approved"},
    )


@pytest.mark.asyncio
async def test_all_authoring_endpoints_require_sign_in(
    checked_env: AuthoringHarness,
) -> None:
    app.dependency_overrides.pop(get_current_user, None)
    response = await checked_env.client.get("/ai-authoring/capabilities")
    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated"


@pytest.mark.asyncio
async def test_capabilities_are_safe_and_server_configured(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EDCRAFT_JUDGE_MODEL", raising=False)
    response = await checked_env.client.get("/ai-authoring/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert set(body["enabled_domains"]) == {"code", "math", "chemistry", "physics"}
    for subject, required in {"math": "H2 Mathematics.", "code": "H2 Computing."}.items():
        prompts = body["syllabus_prompts"][subject].values()
        assert any(prompt.startswith(required) for prompt in prompts)
    assert body["difficulty_labels"] == ["easy", "medium", "hard"]
    assert body["model_profiles"] == [
        {
            "id": "test-profile",
            "label": "Test author",
            "provider": "stub",
            "model": "stub-model",
        }
    ]
    assert body["max_quantity"] == 50
    assert body["min_distractors"] == 1
    assert body["max_distractors"] == 10
    assert body["default_distractors"] == 3
    assert body["judge"] is None
    assert "api_key" not in response.text
    assert "http" not in response.text


async def test_biology_is_excluded_from_authoring_capabilities_even_if_configured(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENABLED_DOMAINS_ENV, "code,math,biology,chemistry,physics")
    response = await checked_env.client.get("/ai-authoring/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert set(body["enabled_domains"]) == {"code", "math", "chemistry", "physics"}
    assert "biology" not in body["syllabus_prompts"]


@pytest.mark.parametrize(
    "materials",
    [None, {"lecture": [{"document": "Lecture.pdf", "pages": [1], "text": "Mitosis"}]}],
    ids=["description", "uploaded-materials"],
)
async def test_biology_jobs_are_rejected_even_if_configured(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch, materials: Any
) -> None:
    monkeypatch.setenv(ENABLED_DOMAINS_ENV, "code,math,biology,chemistry,physics")
    response = await checked_env.client.post(
        "/ai-authoring/jobs",
        json=payload(
            domain="biology", prompt="Write a question about mitosis", materials=materials
        ),
    )
    assert response.status_code == 422, response.text
    assert any(
        error["loc"] == ["body", "domain"] and "Unsupported domain 'biology'" in error["msg"]
        for error in response.json()["detail"]
    )
    history = await checked_env.client.get("/ai-authoring/jobs")
    assert history.json() == []


@pytest.mark.asyncio
async def test_capabilities_reflect_the_domain_registry(
    checked_env: AuthoringHarness, stub_domain: Any
) -> None:
    registered = await checked_env.client.get("/ai-authoring/capabilities")
    assert registered.status_code == 200
    assert registered.json()["enabled_domains"] == ["code", "math", "stub"]

    unregister_domain("stub")
    try:
        missing = await checked_env.client.get("/ai-authoring/capabilities")
        assert missing.status_code == 200
        assert missing.json()["enabled_domains"] == ["code", "math"]
    finally:
        register_domain("stub", StubDomain)


@pytest.mark.asyncio
async def test_review_preview_approval_and_generation_flow(checked_env: AuthoringHarness) -> None:
    env = checked_env
    job_id = await complete_job(env)
    status = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
    assert status["result"]["status"] == "checked"
    assert status["approval"] is None

    envelope = await review(env, job_id)
    digest = envelope["artifact_sha256"]
    assert envelope["artifact_id"] == status["result"]["artifact_id"]
    assert envelope["domain"] == "code"
    assert envelope["request"]["prompt"] == payload()["prompt"]
    assert envelope["template"]["language"] == "python"
    assert envelope["template"]["candidate"]["code"].startswith("def calculate")
    assert envelope["template"]["candidate"]["question_template"]
    assert envelope["template"]["candidate"]["distractors"]
    assert envelope["template"]["template_id"] == "arithmetic.linear_sum"
    assert envelope["candidate_is_historical_attempt"] is True
    assert envelope["candidate"]["code"] == envelope["template"]["candidate"]["code"]
    assert envelope["fixed_plan"] == ["code_validate_answers_and_distractors"]
    assert envelope["validation_limits"]["examples_checked"] == 4
    assert envelope["attempts"][0]["checks"][0]["status"] == "passed"
    assert "never-return-this" not in str(envelope)
    assert "raw exception text" not in str(envelope)
    assert "provider_settings" not in str(envelope)
    assert "api_key" not in str(envelope)

    preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
    again = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
    assert preview.status_code == 200, preview.text
    assert preview.json() == again.json()
    assert preview.json()["question"]["question"]["code"].startswith("def calculate")
    assert preview.json()["question"]["seed"] == 7
    assert preview.json()["artifact_sha256"] == digest
    assert env.executor.calls == 1

    unapproved = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 5, "quantity": 2},
    )
    assert unapproved.status_code == 409

    stale = await approve(env, job_id, "0" * 64)
    assert stale.status_code == 409

    approved = await approve(env, job_id, digest)
    assert approved.status_code == 200, approved.text
    assert approved.json()["decision"] == "approved"

    generated = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 5, "quantity": 3},
    )
    assert generated.status_code == 200, generated.text
    batch = generated.json()
    assert batch["requested_quantity"] == 3
    assert batch["actual_quantity"] == 3
    assert [question["seed"] for question in batch["questions"]] == [5, 6, 7]
    assert batch["duplicates"] == batch["actual_quantity"] - batch["distinct_count"]
    assert batch["artifact_sha256"] == digest

    repeated = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 5, "quantity": 3},
    )
    assert repeated.json() == batch
    stored = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
    assert stored["last_generation"]["base_seed"] == 5
    assert stored["last_generation"]["requested_quantity"] == 3
    assert stored["last_generation"]["artifact_sha256"] == digest

    rejected = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/approval",
        json={"artifact_sha256": digest, "decision": "rejected"},
    )
    assert rejected.status_code == 200
    blocked = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 5, "quantity": 1},
    )
    assert blocked.status_code == 409

    reapproved = await approve(env, job_id, digest)
    assert reapproved.status_code == 200
    assert env.executor.calls == 1

    listed = await env.client.get("/ai-authoring/jobs")
    assert listed.status_code == 200
    assert [item["job_id"] for item in listed.json()] == [str(job_id)]
    assert listed.json()[0]["result_status"] == "checked"

    env.user.id = uuid4()
    assert (await env.client.get(f"/ai-authoring/jobs/{job_id}")).status_code == 404
    assert (await env.client.get("/ai-authoring/jobs")).json() == []


@pytest.mark.asyncio
async def test_real_scripted_library_pipeline_round_trips_through_api(
    tmp_path: Path,
) -> None:
    async with env_for(tmp_path, run_scripted_pipeline) as env:
        job_id = await complete_job(env)
        envelope = await review(env, job_id)
        assert envelope["template"]["candidate"]["code"].startswith("def calculate")
        assert envelope["checks"][0]["status"] == "passed"
        assert envelope["validation_limits"]["examples_checked"] > 0

        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 200
        preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 3})
        assert preview.status_code == 200, preview.text
        assert preview.json()["question"]["template_id"] == envelope["template"]["template_id"]
        batch = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 3, "quantity": 2},
        )
        assert batch.status_code == 200, batch.text
        assert [item["seed"] for item in batch.json()["questions"]] == [3, 4]


@pytest.mark.asyncio
async def test_real_scripted_math_pipeline_round_trips_through_api(
    tmp_path: Path,
) -> None:
    async with env_for(tmp_path, run_scripted_math_pipeline) as env:
        job_id = await complete_job(
            env,
            domain="math",
            prompt="Create a linear equation question for x",
            difficulty="medium",
        )
        envelope = await review(env, job_id)
        assert envelope["request"]["domain"] == "math"
        candidate = envelope["template"]["candidate"]
        assert candidate["item"]["topic"] == "school.linear"
        assert candidate["item"]["body"]["goal"] == {
            "kind": "solve",
            "symbol": "x",
            "symbols": [],
            "expr": None,
            "point": None,
            "order": 1,
            "domain": "real",
            "matrix": None,
        }
        assert len(candidate["item"]["body"]["distractors"]) == 3
        assert envelope["validation_limits"]["checking_mode"] == "property_based"
        assert envelope["validation_limits"]["examples_checked"] == 12
        assert envelope["validation_limits"]["whole_domain"] is True
        assert envelope["validation_limits"]["declared_domain_size"] == 12
        assert [check["tool"] for check in envelope["checks"]] == [
            "math_verify_item_spec",
            "math_validate_options",
            "assess_template_difficulty",
            "assess_template_relevance",
            "application_visible_variants",
        ]
        assert all(check["status"] == "passed" for check in envelope["checks"])
        assert [check["advisory"] for check in envelope["checks"]] == [
            False,
            False,
            True,
            True,
            False,
        ]

        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 200
        preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 3})
        assert preview.status_code == 200, preview.text
        instance = MathQuestionInstance.model_validate(preview.json()["question"])
        assert instance.answer == instance.choices[instance.correct_index]
        batch = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 3, "quantity": 2},
        )
        assert batch.status_code == 200, batch.text
        assert batch.json()["domain"] == "math"
        assert [item["seed"] for item in batch.json()["questions"]] == [3, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "prompt", "item", "question_template", "case_id", "expected_answers"),
    [
        (
            "chemistry",
            "Ask how many oxygen atoms appear in a displayed number of formula units.",
            {
                "kind": "atom_count",
                "formula": "Ca(OH)2",
                "element": "O",
                "molecule_counts": [1, 2],
                "proposed_atoms_per_molecule": 2,
                "distractor_atoms_per_molecule": [0, 1, 3, 4, 5, 6],
            },
            "A sample of {formula} contains this many formula units: {molecule_count}. "
            "How many atoms of {element} are in the sample?",
            "atom_count",
            {"2", "4"},
        ),
        (
            "physics",
            "Find the signed acceleration given the net force and mass.",
            {
                "kind": "quantitative",
                "parameters": [
                    {"name": "F", "unit": "N", "values": ["4", "6"]},
                    {"name": "m", "unit": "kg", "values": ["2"]},
                ],
                "steps": [{"name": "a", "law": "newton_acceleration", "inputs": ["F", "m"]}],
                "decimals": 0,
                "proposed_answer": {"op": "div", "args": [{"param": "F"}, {"param": "m"}]},
                "distractors": [
                    {"op": "mul", "args": [{"param": "F"}, {"param": "m"}]},
                    {"op": "add", "args": [{"param": "F"}, {"param": "m"}]},
                    {"op": "div", "args": [{"param": "m"}, {"param": "F"}]},
                    {"param": "F"},
                    {"op": "neg", "args": [{"param": "F"}]},
                    {"const": "0"},
                ],
            },
            "A cart of mass {m} moves along a track. A constant resultant force of {F} "
            "acts along the positive direction. Find the signed acceleration.",
            "newton_acceleration",
            {"2 m/s²", "3 m/s²"},
        ),
    ],
)
async def test_fresh_science_task_round_trips_through_the_registered_domain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    domain: str,
    prompt: str,
    item: dict[str, Any],
    question_template: str,
    case_id: str,
    expected_answers: set[str],
) -> None:
    monkeypatch.setenv(ENABLED_DOMAINS_ENV, domain)
    checker = f"{domain}_verify_authored_task"
    task_model = AtomCountTask if domain == "chemistry" else QuantitativeTask
    # The locked wheel predates wording. The sibling source enables the new protocol.
    requires_wording = "question_template" in task_model.model_fields
    if requires_wording:
        item = {**item, "question_template": question_template}

    class ScriptedTaskAuthor:
        provider = "stub"
        model = "stub-model"

        def generation_settings(self) -> dict[str, str]:
            return {"mode": "scripted"}

        def generate(
            self, request: StructuredGenerationRequest[Any]
        ) -> PlannedGenerationResponse[Any]:
            assert checker in request.offered_tool_names
            return request.response_model.model_validate(
                {"proposal": {"item": item}, "checks": [{"name": checker, "arguments": {}}]}
            )

    def run(
        command: AuthoringJobCommand,
        credentials: object | None = None,
        on_progress: Callable[[AuthoringProgress], None] | None = None,
    ) -> AuthoringJobRecord:
        return run_authoring_job_sync(
            command, provider_factory=lambda _: ScriptedTaskAuthor(), on_progress=on_progress
        )

    async with env_for(tmp_path, run) as env:
        job_id = await complete_job(env, domain=domain, prompt=prompt, difficulty="medium")
        envelope = await review(env, job_id)
        assert any(
            check["tool"] == checker and check["status"] == "passed" and not check["advisory"]
            for check in envelope["checks"]
        )
        [review_case] = envelope["template"]["case_previews"]
        assert review_case["case_id"] == case_id
        assert review_case["seed"] == 0
        assert envelope["requires_wording_review"] is requires_wording
        digest = envelope["artifact_sha256"]
        preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 0})
        assert preview.status_code == 200, preview.text
        question_preview = preview.json()["question"]
        if requires_wording:
            receipt = question_preview.pop("calculation_review")
            assert receipt == review_case["calculation_review"]
            assert receipt["answer"] == review_case["answer"]
            assert review_case["question"].startswith(question_template.split("{", 1)[0])
            assert (await approve(env, job_id, digest)).status_code == 422
            decision = await env.client.post(
                f"/ai-authoring/jobs/{job_id}/approval",
                json={"artifact_sha256": digest, "decision": "approved", "wording_reviewed": True},
            )
        else:
            decision = await approve(env, job_id, digest)
        assert decision.status_code == 200, decision.text
        assert decision.json()["wording_reviewed"] is requires_wording
        url = f"/ai-authoring/jobs/{job_id}/generate"
        args = {"artifact_sha256": digest, "seed": 0, "quantity": 8}
        response = await env.client.post(url, json=args)
        assert response.status_code == 200, response.text
        batch = response.json()["questions"]
        assert {question["answer"] for question in batch} == expected_answers
        assert len({question["question"] for question in batch}) == 2
        assert all(
            len(set(question["choices"])) == 4
            and question["choices"][question["correct_index"]] == question["answer"]
            and "calculation_review" not in question
            for question in batch
        )
        assert batch[0] == question_preview
        assert (batch[0]["question"], batch[0]["choices"]) == (
            review_case["question"],
            review_case["choices"],
        )
        replay = await env.client.post(url, json=args)
        assert replay.status_code == 200, replay.text
        assert replay.json()["questions"] == batch


@pytest.mark.asyncio
async def test_stub_domain_round_trips_through_the_real_service(
    tmp_path: Path, stub_domain: Any
) -> None:
    async with env_for(tmp_path, StaticExecutor(make_stub_checked_report)) as env:
        job_id = await complete_job(env, domain="stub")
        status = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
        assert status["result"]["domain"] == "stub"

        envelope = await review(env, job_id)
        assert envelope["request"]["domain"] == "stub"
        assert envelope["template"]["template_id"] == "stub.greeting"
        assert envelope["template"]["candidate"]["instructions"] == "Choose the greeting."
        assert envelope["validation_limits"] is None
        assert envelope["candidate"]["choices"] == ["Hello", "Hi", "Hey"]
        assert envelope["requires_wording_review"] is False
        digest = envelope["artifact_sha256"]

        assert (await approve(env, job_id, "0" * 64)).status_code == 409
        decision = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/approval",
            json={"artifact_sha256": digest, "decision": "approved", "wording_reviewed": True},
        )
        assert decision.status_code == 200, decision.text
        assert decision.json()["wording_reviewed"] is False

        preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
        assert preview.status_code == 200, preview.text
        assert preview.json()["domain"] == "stub"
        assert preview.json()["question"]["template_id"] == "stub.greeting"
        assert preview.json()["question"]["seed"] == 7

        generated = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 4, "quantity": 2},
        )
        assert generated.status_code == 200, generated.text
        batch = generated.json()
        assert batch["domain"] == "stub"
        assert [question["seed"] for question in batch["questions"]] == [4, 5]
        assert all(item["template_id"] == "stub.greeting" for item in batch["questions"])

        listed = (await env.client.get("/ai-authoring/jobs")).json()
        assert listed[0]["domain"] == "stub"


@pytest.mark.asyncio
async def test_math_domain_round_trips_through_the_real_service(tmp_path: Path) -> None:
    async with env_for(tmp_path, StaticExecutor(make_math_checked_report)) as env:
        job_id = await complete_job(env, domain="math", difficulty="medium")
        status = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
        assert status["result"]["domain"] == "math"
        assert status["result"]["status"] == "checked"

        listed = (await env.client.get("/ai-authoring/jobs")).json()
        assert listed[0]["domain"] == "math"

        envelope = await review(env, job_id)
        assert envelope["domain"] == "math"
        assert envelope["request"]["domain"] == "math"
        assert envelope["template"]["template_id"] == "math.medium.linear_equation"
        assert envelope["template"]["language"] is None
        candidate = envelope["template"]["candidate"]
        assert candidate["item"]["topic"] == "school.linear"
        assert candidate["item"]["parameters"] == [
            {"name": "a", "values": ["2", "3", "5"]},
            {"name": "b", "values": ["1", "4"]},
            {"name": "c", "values": ["7", "10"]},
        ]
        assert len(candidate["item"]["body"]["distractors"]) == 3

        limits = envelope["validation_limits"]
        assert limits["validator_version"] == "mcp-math-template-v1"
        assert limits["checking_mode"] == "property_based"
        assert limits["examples_checked"] == 12
        assert limits["execution_calls"] == 12
        assert limits["max_examples"] == 100
        assert limits["max_execution_calls"] == 400
        assert limits["whole_domain"] is True
        assert limits["declared_domain_size"] == 12
        assert limits["seed"] == 0
        assert limits["timeout_seconds"] == 15.0

        assert [check["tool"] for check in envelope["checks"]] == [
            "math_verify_item_spec",
            "math_validate_options",
            "assess_template_difficulty",
            "assess_template_relevance",
        ]
        assert [check["advisory"] for check in envelope["checks"]] == [
            False,
            False,
            True,
            True,
        ]
        digest = envelope["artifact_sha256"]

        assert (await approve(env, job_id, "0" * 64)).status_code == 409

        preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
        assert preview.status_code == 200, preview.text
        assert preview.json()["domain"] == "math"
        question = MathQuestionInstance.model_validate(preview.json()["question"])
        assert question.template_id == "math.medium.linear_equation"
        assert question.seed == 7
        assert set(question.parameters) == {"a", "b", "c"}
        assert question.answer == question.choices[question.correct_index]
        assert len(question.choices) == len(set(question.choices))
        assert question.requires_manual_review is True

        assert (await approve(env, job_id, digest)).status_code == 200
        generated = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 5, "quantity": 3},
        )
        assert generated.status_code == 200, generated.text
        batch = generated.json()
        assert batch["domain"] == "math"
        assert [item["seed"] for item in batch["questions"]] == [5, 6, 7]
        for item in batch["questions"]:
            instance = MathQuestionInstance.model_validate(item)
            assert instance.answer == instance.choices[instance.correct_index]
            assert len(instance.choices) == len(set(instance.choices))


@pytest.mark.asyncio
async def test_stub_domain_survives_a_service_restart(tmp_path: Path, stub_domain: Any) -> None:
    settings = AuthoringSettings(
        storage_dir=tmp_path / "authoring",
        model_profiles=[PROFILE],
        shutdown_timeout_seconds=1.0,
    )
    owner = uuid4()
    first = AiAuthoringService(
        settings, store=AuthoringStore(settings), executor=StaticExecutor(make_stub_checked_report)
    )
    await first.startup()
    try:
        submitted = await first.submit(
            owner,
            SubmitAuthoringJobRequest(
                domain="stub",
                prompt="Write a greeting question",
                difficulty="easy",
                num_distractors=3,
                model_profile="test-profile",
            ),
        )
        await first.wait_for_idle()
        envelope = await first.review(owner, submitted.job_id)
        assert envelope.artifact_sha256 is not None
        await first.decide(
            owner,
            submitted.job_id,
            ApprovalRequest(
                artifact_sha256=envelope.artifact_sha256,
                decision="approved",
            ),
        )
    finally:
        await first.shutdown(0.5)

    second = AiAuthoringService(
        settings, store=AuthoringStore(settings), executor=StaticExecutor(make_stub_checked_report)
    )
    await second.startup()
    try:
        reloaded = await second.review(owner, submitted.job_id)
        assert reloaded.state == "completed"
        assert reloaded.request.domain == "stub"
        assert reloaded.approval is not None
        assert reloaded.approval.decision == "approved"
        preview = await second.preview(owner, submitted.job_id, 11)
        assert preview.domain == "stub"
        assert preview.question["template_id"] == "stub.greeting"
        batch = await second.generate(
            owner,
            submitted.job_id,
            GenerateRequest(
                artifact_sha256=reloaded.artifact_sha256 or "",
                seed=11,
                quantity=1,
            ),
        )
        assert batch.domain == "stub"
    finally:
        await second.shutdown(0.5)


@pytest.mark.asyncio
async def test_advisory_mismatch_is_visible_but_never_blocks(
    tmp_path: Path,
) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command, advisory_failure=True)),
    ) as env:
        job_id = await complete_job(env)
        envelope = await review(env, job_id)
        assert envelope["difficulty"]["decision"] == "advisory_mismatch"
        advisory = [check for check in envelope["checks"] if check["advisory"]]
        technical = [check for check in envelope["checks"] if not check["advisory"]]
        assert advisory and advisory[0]["status"] == "failed"
        assert technical and technical[0]["status"] == "passed"
        approved = await approve(env, job_id, envelope["artifact_sha256"])
        assert approved.status_code == 200
        generated = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={
                "artifact_sha256": envelope["artifact_sha256"],
                "seed": 0,
                "quantity": 2,
            },
        )
        assert generated.status_code == 200


@pytest.mark.asyncio
async def test_generate_enforces_configured_max_quantity(tmp_path: Path) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command)),
        max_quantity=2,
    ) as env:
        job_id = await complete_job(env)
        envelope = await review(env, job_id)
        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 200

        too_many = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 0, "quantity": 3},
        )
        assert too_many.status_code == 422
        allowed = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 0, "quantity": 2},
        )
        assert allowed.status_code == 200
        assert allowed.json()["actual_quantity"] == 2


@pytest.mark.asyncio
async def test_technical_failure_has_no_usable_artifact(tmp_path: Path) -> None:
    async with env_for(
        tmp_path, StaticExecutor(lambda command: make_needs_review_report(command))
    ) as env:
        job_id = await complete_job(env)
        status = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
        assert status["result"]["status"] == "needs_review"
        listed = (await env.client.get("/ai-authoring/jobs")).json()
        assert listed[0]["state"] == "completed"
        assert listed[0]["result_status"] == "needs_review"
        envelope = await review(env, job_id)
        assert envelope["artifact_id"] is None
        assert envelope["artifact_sha256"] is None
        assert envelope["template"] is None
        assert any(check["status"] == "failed" for check in envelope["checks"])
        assert (await approve(env, job_id, "0" * 64)).status_code == 409
        assert (
            await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 0})
        ).status_code == 409
        assert (
            await env.client.post(
                f"/ai-authoring/jobs/{job_id}/generate",
                json={"artifact_sha256": "0" * 64, "seed": 0, "quantity": 1},
            )
        ).status_code == 409


@pytest.mark.asyncio
async def test_advisory_unavailable_is_visible_but_never_blocks(
    tmp_path: Path,
) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command, advisory_unavailable=True)),
    ) as env:
        job_id = await complete_job(env)
        envelope = await review(env, job_id)
        advisory = [check for check in envelope["checks"] if check["advisory"]]
        assert advisory and advisory[0]["status"] == "error"
        assert advisory[0]["error"] == "Check did not complete."
        assert "ADVISORY_ASSESSMENT_UNAVAILABLE" in envelope["warnings"]
        assert "raw advisory transport failure" not in str(envelope)
        assert (await approve(env, job_id, envelope["artifact_sha256"])).status_code == 200
        generated = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={
                "artifact_sha256": envelope["artifact_sha256"],
                "seed": 0,
                "quantity": 1,
            },
        )
        assert generated.status_code == 200


@pytest.mark.asyncio
async def test_checked_status_with_failed_technical_evidence_is_not_usable(
    tmp_path: Path,
) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command, technical_failure=True)),
    ) as env:
        job_id = await complete_job(env)
        envelope = await review(env, job_id)
        assert envelope["artifact_sha256"]
        assert any(
            check["status"] == "failed" and not check["advisory"] for check in envelope["checks"]
        )
        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 409
        assert (
            await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 0})
        ).status_code == 409
        assert (
            await env.client.post(
                f"/ai-authoring/jobs/{job_id}/generate",
                json={"artifact_sha256": digest, "seed": 0, "quantity": 1},
            )
        ).status_code == 409


@pytest.mark.asyncio
async def test_tampered_artifact_is_rejected_everywhere(checked_env: AuthoringHarness) -> None:
    env = checked_env
    job_id = await complete_job(env)
    envelope = await review(env, job_id)
    artifact_path = env.store.root / "artifacts" / str(job_id) / "artifact.json"
    artifact_path.write_bytes(b'{"tampered":true}')

    assert (await env.client.get(f"/ai-authoring/jobs/{job_id}/review")).status_code == 409
    assert (
        await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 0})
    ).status_code == 409
    assert (await approve(env, job_id, envelope["artifact_sha256"])).status_code == 409
    assert (
        await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={
                "artifact_sha256": envelope["artifact_sha256"],
                "seed": 0,
                "quantity": 1,
            },
        )
    ).status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "invalid"])
async def test_damaged_review_report_fails_closed_everywhere(
    checked_env: AuthoringHarness, damage: str
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    envelope = await review(env, job_id)
    digest = envelope["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    report_path = env.store.root / "artifacts" / str(job_id) / "report.json"
    if damage == "missing":
        report_path.unlink()
    else:
        report_path.write_bytes(b"not a valid authoring report")

    assert (await env.client.get(f"/ai-authoring/jobs/{job_id}/review")).status_code == 409
    assert (await approve(env, job_id, digest)).status_code == 409
    assert (
        await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 0})
    ).status_code == 409
    assert (
        await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "seed": 0, "quantity": 1},
        )
    ).status_code == 409

    stored = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
    assert stored["last_generation"] is None
    assert stored["approval"]["decision"] == "approved"


@pytest.mark.asyncio
async def test_teacher_preview_requires_wording_confirmation_without_exporting_the_receipt(
    tmp_path: Path, stub_domain: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TeacherPreview(StubQuestion):
        calculation_review: str

    def preview_question(
        domain: StubDomain, artifact: StubValidatedTemplate, *, seed: int
    ) -> StubQuestion:
        question = domain.generate_question(artifact, seed=seed)
        if seed == 0:
            return question
        return TeacherPreview(
            **question.model_dump(), calculation_review=f"Checked calculation for seed {seed}"
        )

    monkeypatch.setattr(StubDomain, "preview_question", preview_question, raising=False)
    monkeypatch.setattr(StubDomain, "preview_question_model", TeacherPreview, raising=False)
    monkeypatch.setattr(StubValidatedTemplate, "requires_wording_review", True, raising=False)

    async with env_for(tmp_path, StaticExecutor(make_stub_checked_report)) as env:
        job_id = await complete_job(env, domain=stub_domain)
        url = f"/ai-authoring/jobs/{job_id}"
        envelope = await review(env, job_id)
        assert envelope["requires_wording_review"] is True
        digest = envelope["artifact_sha256"]
        generation = {"artifact_sha256": digest, "seed": 7, "quantity": 1}

        invalid_preview = await env.client.post(f"{url}/preview", json={"seed": 0})
        assert invalid_preview.status_code == 409, invalid_preview.text

        # A persisted decision from an earlier backend omits wording_reviewed.
        env.store.save_approval(
            job_id,
            ApprovalRecord(
                decision="approved",
                artifact_sha256=digest,
                reviewer_id=env.user.id,
                reviewer=str(env.user.id),
                decided_at=datetime.now(UTC),
            ),
        )
        assert (await review(env, job_id))["approval"]["wording_reviewed"] is False
        blocked = await env.client.post(f"{url}/generate", json=generation)
        assert blocked.status_code == 409, blocked.text

        rejected = await env.client.post(
            f"{url}/approval",
            json={"artifact_sha256": digest, "decision": "rejected", "wording_reviewed": True},
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["wording_reviewed"] is False

        preview = await env.client.post(f"{url}/preview", json={"seed": 7})
        assert preview.status_code == 200, preview.text
        assert preview.json()["artifact_sha256"] == digest
        question = preview.json()["question"]
        assert question.pop("calculation_review") == "Checked calculation for seed 7"

        unchecked = await approve(env, job_id, digest)
        assert unchecked.status_code == 422, unchecked.text
        assert "Review the question wording" in unchecked.json()["detail"]

        confirmed = await env.client.post(
            f"{url}/approval",
            json={"artifact_sha256": digest, "decision": "approved", "wording_reviewed": True},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["artifact_sha256"] == digest
        assert confirmed.json()["wording_reviewed"] is True
        assert (await review(env, job_id))["approval"]["wording_reviewed"] is True

        batch = await env.client.post(f"{url}/generate", json=generation)
        assert batch.status_code == 200, batch.text
        assert batch.json()["questions"] == [question]


@pytest.mark.asyncio
async def test_preview_and_batch_handle_rejected_seeds_off_the_request_loop(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    digest = (await review(env, job_id))["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    request_thread = threading.get_ident()
    generate = AiAuthoringService._generate_raw

    def generate_with_one_rejection(artifact: Any, domain: Any, seed: int) -> dict[str, Any]:
        assert threading.get_ident() != request_thread
        if seed == 7:
            raise ValueError("Private worker failure details")
        return generate(artifact, domain, seed)

    monkeypatch.setattr(
        AiAuthoringService, "_generate_raw", staticmethod(generate_with_one_rejection)
    )

    preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
    assert preview.status_code == 409, preview.text
    assert preview.json() == {
        "detail": "The artifact could not produce a question for this seed.",
        "error_type": "AuthoringConflict",
    }

    batch = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 7, "quantity": 2},
    )
    assert batch.status_code == 200, batch.text
    assert [question["seed"] for question in batch.json()["questions"]] == [8]
    assert batch.json()["warnings"] == [
        "Seed 7 did not produce a usable question from the finite template domain."
    ]


@pytest.mark.asyncio
async def test_worker_failure_stops_generation_and_is_reported_as_unavailable(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    digest = (await review(env, job_id))["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    generate = TemplateApplication.generate_question
    attempted_seeds: list[int] = []

    def failing_worker(self: TemplateApplication, *args: Any, **kwargs: Any) -> Any:
        seed = kwargs["seed"]
        attempted_seeds.append(seed)
        if seed == 8:
            raise GenerationWorkerUnavailable("Private worker failure details")
        return generate(self, *args, **kwargs)

    monkeypatch.setattr(TemplateApplication, "generate_question", failing_worker)
    preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 8})
    assert preview.status_code == 503, preview.text
    assert preview.json()["detail"] == "The question checker is unavailable. Try again shortly."

    attempted_seeds.clear()
    batch = await env.client.post(
        f"/ai-authoring/jobs/{job_id}/generate",
        json={"artifact_sha256": digest, "seed": 7, "quantity": 3},
    )
    assert batch.status_code == 503, batch.text
    assert batch.json() == preview.json()
    assert attempted_seeds == [7, 8]
    stored = await env.client.get(f"/ai-authoring/jobs/{job_id}")
    assert stored.json()["last_generation"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("first_seed_usable", [True, False])
async def test_batch_time_limit_keeps_only_completed_questions(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch, first_seed_usable: bool
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    digest = (await review(env, job_id))["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    preview = await env.client.post(f"/ai-authoring/jobs/{job_id}/preview", json={"seed": 7})
    assert preview.status_code == 200, preview.text
    checked_question = preview.json()["question"]
    assert isinstance(checked_question, dict)

    release = threading.Event()
    finished = threading.Event()
    attempted_seeds: list[int] = []

    def slow_worker(artifact: Any, domain: Any, seed: int) -> dict[str, Any]:
        attempted_seeds.append(seed)
        if seed == 7 and not first_seed_usable:
            raise ValueError("Invalid concrete question")
        if seed == 8:
            try:
                assert release.wait(5)
            finally:
                finished.set()
        return checked_question

    monkeypatch.setattr(ai_authoring_service, "_EXPANSION_TIMEOUT_SECONDS", 0.25)
    monkeypatch.setattr(AiAuthoringService, "_generate_raw", staticmethod(slow_worker))
    try:
        async with asyncio.timeout(2):
            batch = await env.client.post(
                f"/ai-authoring/jobs/{job_id}/generate",
                json={"artifact_sha256": digest, "seed": 7, "quantity": 3},
            )
        assert attempted_seeds == [7, 8]
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 2)

    stored = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()["last_generation"]
    if first_seed_usable:
        assert batch.status_code == 200, batch.text
        assert [question["seed"] for question in batch.json()["questions"]] == [7]
        assert batch.json()["warnings"] == [
            "The batch reached the server time limit after 1 of 3 seeds. "
            "Try a smaller batch for the remaining seeds."
        ]
        assert stored["actual_quantity"] == 1
        assert stored["requested_quantity"] == 3
    else:
        assert batch.status_code == 503, batch.text
        assert batch.json()["detail"] == (
            "Question generation exceeded the server time limit. Try a smaller batch."
        )
        assert stored is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["preview", "generate"])
async def test_expansion_times_out_while_waiting_for_a_worker_slot(
    checked_env: AuthoringHarness, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    digest = (await review(env, job_id))["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    request: dict[str, Any] = {"seed": 7}
    if route == "generate":
        request.update(artifact_sha256=digest, quantity=3)

    release = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as occupied_executor:
        occupied_executor.submit(release.wait)
        monkeypatch.setattr(ai_authoring_service, "_EXPANSION_EXECUTOR", occupied_executor)
        monkeypatch.setattr(ai_authoring_service, "_EXPANSION_TIMEOUT_SECONDS", 0.05)
        try:
            async with asyncio.timeout(2):
                response = await env.client.post(
                    f"/ai-authoring/jobs/{job_id}/{route}", json=request
                )
            assert response.status_code == 503, response.text
            assert response.json()["detail"] == (
                "The question checker did not respond in time. Try again shortly."
                if route == "preview"
                else "Question generation exceeded the server time limit. Try a smaller batch."
            )
        finally:
            release.set()

    stored = await env.client.get(f"/ai-authoring/jobs/{job_id}")
    assert stored.json()["last_generation"] is None


@pytest.mark.asyncio
async def test_generation_rechecks_revoked_approval_under_store_lock(
    checked_env: AuthoringHarness,
) -> None:
    env = checked_env
    job_id = await complete_job(env)
    envelope = await review(env, job_id)
    digest = envelope["artifact_sha256"]
    assert (await approve(env, job_id, digest)).status_code == 200

    original_read_artifact = env.store.read_artifact
    entered = threading.Event()
    release = threading.Event()

    def gated_read_artifact(target_job_id: UUID) -> bytes:
        if not entered.is_set():
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test generate gate timed out")
        return original_read_artifact(target_job_id)

    env.store.read_artifact = gated_read_artifact  # type: ignore[assignment]
    try:
        generating = asyncio.create_task(
            env.client.post(
                f"/ai-authoring/jobs/{job_id}/generate",
                json={"artifact_sha256": digest, "seed": 0, "quantity": 1},
            )
        )
        assert await asyncio.to_thread(entered.wait, 2)
        rejected = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/approval",
            json={"artifact_sha256": digest, "decision": "rejected"},
        )
        assert rejected.status_code == 200, rejected.text
        release.set()
        generated = await generating
        assert generated.status_code == 409, generated.text
    finally:
        release.set()

    stored = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
    assert stored["last_generation"] is None
    assert stored["approval"]["decision"] == "rejected"


@pytest.mark.asyncio
async def test_non_default_distractor_count_is_accepted_and_stored(
    checked_env: AuthoringHarness,
) -> None:
    response = await checked_env.client.post("/ai-authoring/jobs", json=payload(num_distractors=7))
    assert response.status_code == 202, response.text

    job_id = UUID(response.json()["job_id"])
    stored = checked_env.store.get_job(job_id)
    assert stored.request.num_distractors == 7


@pytest.mark.asyncio
async def test_strict_input_bounds_and_unknown_profile(checked_env: AuthoringHarness) -> None:
    env = checked_env
    for bad_payload in (
        payload(prompt=""),
        payload(prompt="   "),
        payload(num_distractors=0),
        payload(num_distractors=11),
        payload(num_distractors=True),
        payload(domain="unsupported-domain"),
        payload(model_profile="missing"),
    ):
        response = await env.client.post("/ai-authoring/jobs", json=bad_payload)
        assert response.status_code == 422, (bad_payload, response.text)

    job_id = await complete_job(env)
    envelope = await review(env, job_id)
    digest = envelope["artifact_sha256"]
    await approve(env, job_id, digest)

    for body in (
        {"artifact_sha256": digest, "seed": 0, "quantity": 0},
        {"artifact_sha256": digest, "seed": 0, "quantity": 51},
        {"artifact_sha256": digest, "seed": -1, "quantity": 1},
        {"artifact_sha256": digest, "seed": 1.5, "quantity": 1},
        {"artifact_sha256": digest, "seed": True, "quantity": 1},
        {"artifact_sha256": digest, "seed": 2_147_483_647, "quantity": 2},
        {"artifact_sha256": "not-a-digest", "seed": 0, "quantity": 1},
    ):
        response = await env.client.post(f"/ai-authoring/jobs/{job_id}/generate", json=body)
        assert response.status_code == 422, (body, response.text)

    for seed in (-1, True, 1.5):
        response = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/preview", json={"seed": seed}
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_admission_is_bounded_and_progress_is_running_only(
    tmp_path: Path,
) -> None:
    release = threading.Event()
    started = threading.Event()

    class BlockingExecutor(StaticExecutor):
        def __call__(self, command: Any, plan: Any, on_progress: Any = None) -> Any:
            on_progress(AuthoringProgress(phase="generating", attempt=1))
            started.set()
            if not release.wait(5):
                raise RuntimeError("test executor timed out")
            return super().__call__(command, plan, on_progress)

    async with env_for(
        tmp_path,
        BlockingExecutor(lambda command: make_checked_report(command)),
        max_queue=1,
    ) as env:
        first = await submit(env)
        assert await asyncio.to_thread(started.wait, 2)
        running = (await env.client.get(f"/ai-authoring/jobs/{first}")).json()
        assert running["state"] == "running"
        assert running["started_at"] is not None
        assert datetime.fromisoformat(running["started_at"]) <= datetime.now(UTC)
        progress = running["progress"]
        assert (progress["phase"], progress["attempt"]) == ("generating", 1)
        assert progress["checks_total"] is None
        assert progress["checks_done"] is None
        assert progress["current_check"] is None
        assert progress["max_attempts"] is None
        assert progress["phase_started_at"] is None

        second = await submit(env)
        assert (await env.client.get(f"/ai-authoring/jobs/{second}")).json()["state"] == "queued"
        third = await env.client.post("/ai-authoring/jobs", json=payload())
        assert third.status_code == 429

        release.set()
        await env.service.wait_for_idle()
        assert (await env.client.get(f"/ai-authoring/jobs/{first}")).json()["state"] == "completed"
        assert (await env.client.get(f"/ai-authoring/jobs/{second}")).json()["state"] == "completed"


@pytest.mark.asyncio
async def test_job_deadline_fails_the_job_and_holds_its_slot(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class SlowExecutor:
        def __call__(self, command: Any, plan: Any, on_progress: Any = None) -> Any:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test executor timed out")
            finished.set()
            return make_checked_report(command)

    async with env_for(
        tmp_path,
        SlowExecutor(),
        max_active_jobs=1,
        max_active_jobs_per_user=1,
        max_inflight_jobs_per_user=1,
        max_queue=0,
        job_timeout_seconds=0.05,
    ) as env:
        job_id = await submit(env)
        assert await asyncio.to_thread(entered.wait, 2)

        job: dict[str, Any] = {}
        for _ in range(100):
            job = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
            if job["state"] == "failed":
                break
            await asyncio.sleep(0.01)
        assert job["state"] == "failed"
        assert job["error"] == {
            "code": "AUTHORING_TIMEOUT",
            "message": "Authoring timed out before the job produced a result.",
        }

        # The executor thread is still alive, so its capacity must stay reserved.
        blocked = await env.client.post("/ai-authoring/jobs", json=payload())
        assert blocked.status_code == 429

        release.set()
        assert await asyncio.to_thread(finished.wait, 2)
        await env.service.wait_for_idle()

        # The late outcome is discarded and the slot is reusable again.
        stored = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
        assert stored["state"] == "failed"
        assert stored["error"]["code"] == "AUTHORING_TIMEOUT"
        await submit(env)
        await env.service.wait_for_idle()


@pytest.mark.asyncio
async def test_cancelled_submit_keeps_a_worker_and_releases_its_slot(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command)),
        max_queue=0,
    ) as env:
        original_create_job = env.store.create_job

        def blocked_create_job(job: StoredJob) -> StoredJob:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test create_job gate timed out")
            return original_create_job(job)

        env.store.create_job = blocked_create_job  # type: ignore[method-assign]
        request = SubmitAuthoringJobRequest(
            prompt="Cancel while the queued job is being persisted",
            difficulty="easy",
            num_distractors=3,
            model_profile="test-profile",
        )
        submission = asyncio.create_task(env.service.submit(env.user.id, request))
        assert await asyncio.to_thread(entered.wait, 2)
        submission.cancel()
        # Let the cancellation reach the submit task before persistence is
        # allowed to finish, so the test exercises the cancellation path.
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await submission
        env.store.create_job = original_create_job  # type: ignore[method-assign]

        await env.service.wait_for_idle()
        jobs = env.store.list_jobs(env.user.id)
        assert len(jobs) == 1
        assert jobs[0].state == "completed"

        # max_queue=0 leaves exactly one slot. A leaked reservation would make
        # the next submission fail with 429 before it could be queued.
        follower = await env.service.submit(
            env.user.id,
            SubmitAuthoringJobRequest(
                prompt="Submit after the cancelled request",
                difficulty="easy",
                num_distractors=3,
                model_profile="test-profile",
            ),
        )
        await env.service.wait_for_idle()
        assert env.store.get_job(follower.job_id).state == "completed"


@pytest.mark.asyncio
async def test_second_cancellation_still_schedules_and_frees_slot(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()

    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command)),
        max_queue=0,
    ) as env:
        original_create_job = env.store.create_job

        def blocked_create_job(job: StoredJob) -> StoredJob:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test create_job gate timed out")
            return original_create_job(job)

        env.store.create_job = blocked_create_job  # type: ignore[method-assign]
        request = SubmitAuthoringJobRequest(
            prompt="Cancel twice while the queued job is being persisted",
            difficulty="easy",
            num_distractors=3,
            model_profile="test-profile",
        )
        submission = asyncio.create_task(env.service.submit(env.user.id, request))
        assert await asyncio.to_thread(entered.wait, 2)
        submission.cancel()
        # Let the first cancellation enter the settlement path, which is still
        # blocked on persistence, before delivering the second cancellation.
        await asyncio.sleep(0.05)
        submission.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await submission
        env.store.create_job = original_create_job  # type: ignore[method-assign]

        await env.service.wait_for_idle()
        jobs = env.store.list_jobs(env.user.id)
        assert len(jobs) == 1
        assert jobs[0].state == "completed"

        # max_queue=0 leaves exactly one slot. A settlement aborted by the
        # second cancellation would leave the job queued with no worker and
        # the reservation held, so this follower would fail with 429.
        follower = await env.service.submit(
            env.user.id,
            SubmitAuthoringJobRequest(
                prompt="Submit after the twice-cancelled request",
                difficulty="easy",
                num_distractors=3,
                model_profile="test-profile",
            ),
        )
        await env.service.wait_for_idle()
        assert env.store.get_job(follower.job_id).state == "completed"


@pytest.mark.asyncio
async def test_create_job_failure_releases_the_admission_slot(tmp_path: Path) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command)),
        max_queue=0,
    ) as env:
        original_create_job = env.store.create_job

        def broken_create_job(job: StoredJob) -> StoredJob:
            raise RuntimeError("storage is full")

        env.store.create_job = broken_create_job  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="storage is full"):
            await env.service.submit(
                env.user.id,
                SubmitAuthoringJobRequest(
                    prompt="Fail while persisting",
                    difficulty="easy",
                    num_distractors=3,
                    model_profile="test-profile",
                ),
            )
        env.store.create_job = original_create_job  # type: ignore[method-assign]

        follower = await env.service.submit(
            env.user.id,
            SubmitAuthoringJobRequest(
                prompt="Submit after a failed write",
                difficulty="easy",
                num_distractors=3,
                model_profile="test-profile",
            ),
        )
        await env.service.wait_for_idle()
        assert env.store.get_job(follower.job_id).state == "completed"


@pytest.mark.asyncio
async def test_schedule_failure_marks_the_job_failed_and_frees_the_slot(
    tmp_path: Path,
) -> None:
    async with env_for(
        tmp_path,
        StaticExecutor(lambda command: make_checked_report(command)),
        max_queue=0,
    ) as env:
        original_start_job = env.service.lifecycle._start_job

        def broken_start_job(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("cannot schedule")

        env.service.lifecycle._start_job = broken_start_job  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="cannot schedule"):
            await env.service.submit(
                env.user.id,
                SubmitAuthoringJobRequest(
                    prompt="Fail while scheduling",
                    difficulty="easy",
                    num_distractors=3,
                    model_profile="test-profile",
                ),
            )
        env.service.lifecycle._start_job = original_start_job  # type: ignore[method-assign]

        jobs = env.store.list_jobs(env.user.id)
        assert len(jobs) == 1
        assert jobs[0].state == "failed"
        assert jobs[0].error is not None
        assert jobs[0].error.code == "AUTHORING_FAILED"

        follower = await env.service.submit(
            env.user.id,
            SubmitAuthoringJobRequest(
                prompt="Submit after a failed schedule",
                difficulty="easy",
                num_distractors=3,
                model_profile="test-profile",
            ),
        )
        await env.service.wait_for_idle()
        assert env.store.get_job(follower.job_id).state == "completed"


@pytest.mark.asyncio
async def test_admission_lease_release_is_idempotent() -> None:
    released: list[UUID] = []
    owner_id = uuid4()

    async def release(owner: UUID) -> None:
        released.append(owner)

    lease = AdmissionLease(owner_id, release)

    await lease.release()
    await lease.release()

    assert released == [owner_id]


@pytest.mark.asyncio
async def test_per_user_limits_keep_capacity_for_other_users(tmp_path: Path) -> None:
    release = threading.Event()
    started = {
        "a1": threading.Event(),
        "a2": threading.Event(),
        "b1": threading.Event(),
    }

    class PerPromptBlockingExecutor(StaticExecutor):
        def __call__(self, command: Any, plan: Any, on_progress: Any = None) -> Any:
            started[command.request["prompt"]].set()
            if not release.wait(5):
                raise RuntimeError("test executor timed out")
            return super().__call__(command, plan, on_progress)

    async with env_for(
        tmp_path,
        PerPromptBlockingExecutor(lambda command: make_checked_report(command)),
        max_active_jobs=4,
        max_active_jobs_per_user=1,
        max_inflight_jobs_per_user=2,
        max_queue=10,
    ) as env:
        owner_a = env.user.id
        first = await submit(env, prompt="a1")
        assert await asyncio.to_thread(started["a1"].wait, 2)

        second = await submit(env, prompt="a2")
        assert (await env.client.get(f"/ai-authoring/jobs/{second}")).json()["state"] == "queued"

        rejected = await env.client.post("/ai-authoring/jobs", json=payload(prompt="a3"))
        assert rejected.status_code == 429

        owner_b = uuid4()
        env.user.id = owner_b
        third = await submit(env, prompt="b1")
        assert await asyncio.to_thread(started["b1"].wait, 2)
        assert not started["a2"].is_set()

        release.set()
        await env.service.wait_for_idle()
        assert env.store.get_owned_job(first, owner_a).state == "completed"
        assert env.store.get_owned_job(second, owner_a).state == "completed"
        assert env.store.get_owned_job(third, owner_b).state == "completed"


@pytest.mark.asyncio
async def test_restart_reconciles_only_unfinished_jobs(checked_env: AuthoringHarness) -> None:
    env = checked_env
    job_id = await complete_job(env)
    envelope = await review(env, job_id)
    assert (await approve(env, job_id, envelope["artifact_sha256"])).status_code == 200

    now = datetime.now(UTC)
    interrupted_id = uuid4()
    store = env.service.store
    store.create_job(
        StoredJob(
            job_id=interrupted_id,
            owner_id=env.user.id,
            request=AuthoringRequestRecord(
                prompt="Interrupted job",
                difficulty="easy",
                num_distractors=3,
                domain="code",
                model_profile="test-profile",
            ),
            provider="stub",
            model="stub-model",
            library_revision="test-revision",
            created_at=now,
            updated_at=now,
        )
    )
    store.mark_started(interrupted_id)

    await env.service.startup()

    interrupted = (await env.client.get(f"/ai-authoring/jobs/{interrupted_id}")).json()
    assert interrupted["state"] == "failed"
    assert interrupted["result"] is None
    assert interrupted["error"]["code"] == "SERVER_RESTARTED"
    assert "restart" in interrupted["error"]["message"].lower()

    completed = (await env.client.get(f"/ai-authoring/jobs/{job_id}")).json()
    assert completed["state"] == "completed"
    assert completed["approval"]["decision"] == "approved"
    assert completed["result"]["artifact_id"] == envelope["artifact_id"]
    assert completed["approval"]["artifact_sha256"] == envelope["artifact_sha256"]


async def test_a_registered_domain_stays_hidden_until_enabled(
    checked_env: AuthoringHarness, stub_domain: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENABLED_DOMAINS_ENV, "code,math")
    response = await checked_env.client.get("/ai-authoring/capabilities")
    assert response.status_code == 200
    assert response.json()["enabled_domains"] == ["code", "math"]


@pytest.mark.asyncio
@pytest.mark.parametrize("subject,family,answer", [("math", "1.1", "7"), ("code", "1.2", "3")])
async def test_legacy_h2_subject_can_review_approve_and_generate(
    tmp_path: Path, subject: str, family: str, answer: str
) -> None:
    from edcraft_validator.application.authoring_api import run_authoring_job_sync
    from edcraft_validator.application.template_workflow import TemplateApplication
    from edcraft_validator.domains.h2.checks import CHECK_NAME
    from edcraft_validator.domains.h2.domain import H2Domain
    from edcraft_validator.mcp.client import FastMcpToolClient
    from edcraft_validator.mcp.server import create_validation_server

    class WorkedExampleAuthor:
        provider = "stub"
        model = "h2-worked-example"

        def generate(self, request):
            return request.response_model.model_validate(
                {
                    "proposal": {"family": family, "example_answer": answer},
                    "checks": [{"name": CHECK_NAME, "arguments": {}}],
                }
            )

    def run(command, credentials=None, on_progress=None):
        return run_authoring_job_sync(
            command,
            domain_factory=H2Domain,
            application_factory=lambda: TemplateApplication(
                tool_client=FastMcpToolClient(create_validation_server())
            ),
            provider_factory=lambda selection: WorkedExampleAuthor(),
            on_progress=on_progress,
        )

    async with env_for(tmp_path, run) as env:
        job_id = await complete_job(
            env, domain=subject, prompt=f"H2 topic {family}", num_distractors=3
        )
        envelope = await review(env, job_id)
        assert envelope["validation_limits"]["examples_checked"] > 0
        candidate = envelope["template"]["candidate"]
        assert candidate["family"] == family
        assert candidate["sample_answer"] in candidate["sample_choices"]
        variants = envelope["template"]["case_previews"]
        assert {v["seed"] for v in variants} == {0, 31, 847}
        assert all(len(v["choices"]) == 4 and v["answer"] in v["choices"] for v in variants)
        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 200
        response = await env.client.post(
            f"/ai-authoring/jobs/{job_id}/generate",
            json={"artifact_sha256": digest, "quantity": 2, "seed": 37},
        )
        assert response.status_code == 200, response.text
        for q in response.json()["questions"]:
            assert len(set(q["choices"])) == 4
            assert q["choices"][q["correct_index"]] == q["answer"]


@pytest.mark.asyncio
async def test_job_keeps_reviewed_upload_separate_from_the_teacher_prompt(tmp_path: Path) -> None:
    lecture_page = {
        "document": "lecture.pdf",
        "page": 3,
        "text": "Python arithmetic: Evaluate `a + b - c` from left to right.",
    }
    prompt = "Trace a Python arithmetic return expression."

    def run(command, credentials=None, on_progress=None):
        assert command.request["materials"] == materials
        return run_scripted_pipeline(command, credentials, on_progress)

    async with env_for(tmp_path, run) as env:
        retrieved = await env.client.post(
            "/ai-authoring/materials/retrieve",
            json={"pages": [lecture_page], "topic": "Python arithmetic", "strategy": "keyword"},
        )
        assert retrieved.status_code == 200, retrieved.text
        [evidence] = retrieved.json()["evidence"]
        assert evidence["text"] == lecture_page["text"]
        materials = {
            "lecture": [
                {
                    "document": evidence["document"],
                    "pages": [evidence["page"]],
                    "text": evidence["text"] + " Trace the returned value.",
                    "edited": True,
                }
            ],
            "exam": {
                "document": "exam.pdf",
                "pages": [2],
                "text": "What does the calculation return?",
                "edited": False,
            },
        }
        job_id = await complete_job(env, prompt=prompt, materials=materials)
        envelope = await review(env, job_id)
        assert envelope["request"]["materials"] == materials
        assert envelope["request"]["prompt"] == prompt
        assert any(
            check["tool"] == "application_material_variants" and check["status"] == "passed"
            for check in envelope["checks"]
        )
        saved = env.store.read_artifact(job_id)
        assert "application_material_variants" in saved.decode()
        digest = envelope["artifact_sha256"]
        assert (await approve(env, job_id, digest)).status_code == 200
        url = f"/ai-authoring/jobs/{job_id}/generate"
        payload = {"artifact_sha256": digest, "seed": 17, "quantity": 2}
        first = await env.client.post(url, json=payload)
        replay = await env.client.post(url, json=payload)
        assert first.status_code == replay.status_code == 200, (first.text, replay.text)
        assert first.json()["questions"] == replay.json()["questions"]
