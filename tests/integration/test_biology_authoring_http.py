"""Compatibility for jobs saved before Biology authoring was retired."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from edcraft_validator.application.authoring_contracts import (
    AuthoringResult,
    CheckExecution,
    GenerationAttempt,
)
from edcraft_validator.artifact_contracts import ValidatedTemplateArtifact
from edcraft_validator.validation.check_contracts import ToolEvidence

from edcraft_backend.services import ai_domains
from edcraft_backend.services.ai_authoring_store import (
    ApprovalRecord,
    AuthoringRequestRecord,
    StoredJob,
)
from tests.integration.test_ai_authoring_api import env_for

_STORED_TEMPLATE = {
    "template_id": "saved-biology-item",
    "difficulty": "easy",
    "item": {"schema_version": "legacy-biology", "text": "A saved question."},
}
_CHECK = "historical_biology_check"
_READ_ONLY = "This subject is no longer supported. Saved jobs are read-only."


@pytest.mark.parametrize("validator_registers_biology", [True, False])
async def test_saved_biology_jobs_remain_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validator_registers_biology: bool
) -> None:
    registered = tuple(name for name in ai_domains.available_domains() if name != "biology")
    if validator_registers_biology:
        registered += ("biology",)
    monkeypatch.setattr(ai_domains, "available_domains", lambda: registered)

    async with env_for(tmp_path, None) as env:
        job_id = uuid4()
        now = datetime.now(UTC)
        store = env.store
        store.create_job(
            StoredJob(
                job_id=job_id,
                owner_id=env.user.id,
                request=AuthoringRequestRecord(
                    domain="biology", prompt="A saved prompt.", difficulty="easy"
                ),
                library_revision="historical",
                created_at=now,
                updated_at=now,
            )
        )
        evidence = ToolEvidence(tool=_CHECK, version="historic", status="passed")
        report = AuthoringResult(
            status="checked",
            provider="stub",
            model="historical",
            domain="biology",
            request={"prompt": "A saved prompt.", "difficulty": "easy"},
            prompt_version="historical",
            fixed_plan=[_CHECK],
            tool_catalogue=[],
            attempts=[
                GenerationAttempt(
                    number=1,
                    candidate={"item": _STORED_TEMPLATE["item"]},
                    executions=[
                        CheckExecution(
                            call_id="saved-check",
                            tool=_CHECK,
                            requested_arguments={},
                            evidence=evidence,
                        )
                    ],
                    pending=[],
                    complete=True,
                    passed=True,
                )
            ],
            artifact=ValidatedTemplateArtifact.model_validate(
                {
                    "artifact_id": "saved-artifact",
                    "template": _STORED_TEMPLATE,
                    "validation": {
                        "validator_version": "historical",
                        "checking_mode": "property_based",
                        "seed": 5,
                    },
                }
            ),
        )
        completed = store.complete_job(job_id, report)
        digest = completed.artifact_sha256
        assert digest is not None
        approval = ApprovalRecord(
            decision="approved",
            artifact_sha256=digest,
            reviewer_id=env.user.id,
            reviewer=str(env.user.id),
            decided_at=now,
        )
        store._mutate(job_id, lambda job: job.model_copy(update={"approval": approval}))

        response = await env.client.get("/ai-authoring/jobs")
        assert response.status_code == 200, response.text
        [entry] = response.json()
        assert (entry["domain"], entry["read_only"]) == ("biology", True)

        url = f"/ai-authoring/jobs/{job_id}"
        response = await env.client.get(url)
        assert response.status_code == 200, response.text
        assert response.json()["read_only"] is True
        assert response.json()["approval"]["decision"] == "approved"

        response = await env.client.get(f"{url}/review")
        assert response.status_code == 200, response.text
        review = response.json()
        assert review["read_only"] is True
        assert review["request"]["prompt"] == "A saved prompt."
        assert review["template"]["candidate"] == _STORED_TEMPLATE
        assert review["fixed_plan"] == [_CHECK]
        assert review["attempts"][0]["checks"][0]["status"] == "passed"
        assert review["validation_limits"]["seed"] == 5
        assert review["approval"]["decision"] == "approved"

        for path, payload in (
            ("preview", {"seed": 3}),
            ("approval", {"decision": "approved", "artifact_sha256": digest}),
            ("approval", {"decision": "rejected", "artifact_sha256": digest}),
            ("generate", {"artifact_sha256": digest, "seed": 3, "quantity": 2}),
        ):
            response = await env.client.post(f"{url}/{path}", json=payload)
            assert response.status_code == 409, response.text
            assert response.json()["detail"] == _READ_ONLY

        saved_job = store.get_owned_job(job_id, env.user.id)
        assert saved_job.approval == approval
        assert saved_job.last_generation is None
