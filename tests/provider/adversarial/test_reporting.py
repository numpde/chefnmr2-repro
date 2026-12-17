"""One Chef Attempt keeps its reporting snapshot and configured disclosure."""

from base64 import b64encode
from hashlib import sha256
import json
import re
import subprocess
import sys
import textwrap
import unittest
from urllib.parse import parse_qs
from unittest.mock import Mock, patch

from nmr_diagnostics import DiagnosticError, Sensitive, Sensitivity, render, snapshot

from application import FailureCode, Session
from provider_core.analysis import AnalysisFailure, AnalysisSuccess, PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter import ModelReportedInterpretationProblem
from provider_core.adapters.nmr.v1.signing import SigningIdentity
from provider_core.api import ProviderAPI
from provider_core.transport import HttpResponse
from provider_fixtures import ProviderCase, ScriptedEndpoint
from wire import ElucidationBatchResult, ModelFailure


def settings(*, allow_external: bool = True) -> ReportingSettings:
    """Build the report policy used by the session contract tests."""
    operator_categories = ["public", "operator", "input"]

    if allow_external:
        operator_categories.append("external")

    return ReportingSettings.from_config(
        {
            "logging": {"level": "WARNING", "namespaces": {"application": "INFO"}},
            "diagnostics": {"operator": operator_categories},
        }
    )


class JobHistoryAPI:
    """Admit the SDK API adapter against two fixed local Jobs."""

    exchange_seconds = 1
    retirement_seconds = 1
    retirement_confirmed = True
    pending_owner = None

    def __init__(self, identity, provider_ref, analysis_kind_ref, inputs):
        self.identity = identity
        self.origin = identity.origin
        self.provider_ref = provider_ref
        self.analysis_kind_ref = analysis_kind_ref
        self.inputs = inputs
        self.started = {}
        self.calls = []

    def new_api(self):
        """Return a real SDK API client over this deterministic wire responder."""

        return ProviderAPI(self.identity, self, expected_topology="dev-local")

    async def exchange(self, request, *, maximum_bytes, owner=None):
        """Return only the fixed Hello, feed, input and Attempt responses."""
        path = request.url.path
        query = parse_qs(request.url.query.decode("ascii"))
        body = json.loads(request.content) if request.content else {}

        self.calls.append((request.method, path, body))

        if path == "/provider/v1/hello":
            response = {
                "schema_id": "nmr.provider.hello_response.v1",
                "provider_ref": self.provider_ref,
                "accepted_at": "2026-12-04T00:00:00Z",
            }
        elif path == "/provider/v1/jobs":
            selected_kind = query["analysis_kind_ref"][0]

            response = {
                "schema_id": "nmr.provider.jobs.list.response.v1",
                "analysis_kind_ref": selected_kind,
                "has_provider_execution_attempt": False,
                "jobs": [
                    {
                        "job_ref": job_ref,
                        "analysis_kind_ref": selected_kind,
                        "input_schema_id": "nmr.job.specification.text.v1",
                        "input_fingerprint": "sha256:" + sha256(raw).hexdigest(),
                        "input_byte_length": len(raw),
                        "created_at": "2026-12-04T00:00:00Z",
                    }
                    for (job_ref, raw) in self.inputs.items()
                    if job_ref not in self.started
                ],
                "next_cursor": None,
            }
        elif path.startswith("/provider/v1/jobs/"):
            job_ref = path.split("/")[-2]
            raw = self.inputs[job_ref]

            response = {
                "schema_id": "nmr.provider.job_input.read.response.v1",
                "job_ref": job_ref,
                "input_schema_id": "nmr.job.specification.text.v1",
                "input_fingerprint": "sha256:" + sha256(raw).hexdigest(),
                "input_byte_length": len(raw),
                "canonical_input_base64": b64encode(raw).decode("ascii"),
            }
        elif path.endswith("/execution-attempts/start"):
            job_ref = body["job_ref"]
            attempt_ref = "execution_attempt:sha256:" + sha256(job_ref.encode()).hexdigest()
            self.started[job_ref] = attempt_ref

            response = {
                "schema_id": "nmr.provider.execution_attempt_start_response.v1",
                "execution_attempt_ref": attempt_ref,
                "job_ref": job_ref,
                "analysis_kind_ref": self.analysis_kind_ref,
                "provider_ref": self.provider_ref,
                "state": "in_progress",
                "started_at": "2026-12-04T00:00:00Z",
                "replayed": False,
            }
        elif path.endswith("/progress"):
            response = {
                "schema_id": "nmr.provider.execution_attempt_progress_response.v1",
                "execution_attempt_ref": path.split("/")[-2],
                "phase": body["phase"],
                "condition_code": body["condition_code"],
                "updated_at": "2026-12-04T00:00:00Z",
            }
        elif path.startswith("/provider/v1/execution-attempts/"):
            attempt_ref = path.rsplit("/", 1)[1]
            job_ref = next(job for (job, reference) in self.started.items() if reference == attempt_ref)

            response = {
                "schema_id": "nmr.provider.execution_attempt_read_response.v1",
                "execution_attempt_ref": attempt_ref,
                "job_ref": job_ref,
                "state": "in_progress",
                "job_state": "open",
            }
        else:
            raise AssertionError(f"Unexpected API request: {request.method} {path}")

        encoded = json.dumps(response).encode()

        if len(encoded) > maximum_bytes:
            raise AssertionError("Fixture response exceeded the SDK byte allowance")

        return HttpResponse(
            200,
            (
                (b"content-type", b"application/json"),
                (b"cache-control", b"no-store"),
                (b"nmr-api-topology", b"dev-local"),
            ),
            encoded,
        )

    async def retire(self, *, owner=None):
        """Satisfy the bounded transport retirement protocol."""

        return None


class SessionReportingTests(ProviderCase):
    """Exercise disclosure policy at the complete Chef Session boundary."""

    def start_session(
        self,
        reporting: ReportingSettings,
        *,
        diagnostic_secrets: tuple[str, ...] = ("unlabelled-policy-value",),
    ) -> Mock:
        """Start a Session with one fixed reporting snapshot."""
        load_reporting = Mock(return_value=reporting)

        self.session = Session(
            self.provider,
            new_interpreter=self.new_interpreter,
            load_reporting=load_reporting,
            diagnostic_secrets=diagnostic_secrets,
        )

        load_reporting.side_effect = AssertionError("The active Session must not reload its settings")

        return load_reporting

    def captured_session(self) -> tuple[ReportingSettings, Mock]:
        """Return the snapshot and loader guard for a new Session."""
        reporting = settings()
        load_reporting = self.start_session(reporting)

        return (reporting, load_reporting)

    async def asyncTearDown(self):
        try:
            await self.session.retire()
        finally:
            await super().asyncTearDown()

    async def test_typed_input_failure_retains_the_session_snapshot(self):
        (reporting, load_reporting) = self.captured_session()
        instructions = self.verified_input(b'{"formula":0,"peaks":{}}')

        with patch.object(ReportingSettings, "load", side_effect=AssertionError("No ambient settings read")):
            outcome = await self.session.prepare(
                self.acknowledged,
                instructions,
                report_condition=self.condition,
            )

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.reporting, reporting)
        load_reporting.assert_called_once_with()
        self.new_interpreter.assert_not_called()
        self.provider.inference.assert_not_called()

    async def test_prose_conversation_receives_the_same_session_snapshot(self):
        (reporting, load_reporting) = self.captured_session()

        self.use_interpreter(
            [
                (
                    "submit_input",
                    {"formula": "C2H6", "peaks": {"c": [10, 10], "h": [[1, 3, "s"], [2, 3, "s"]]}},
                )
            ]
        )

        with patch.object(ReportingSettings, "load", side_effect=AssertionError("No ambient settings read")):
            await self.prepare_prose()

        self.assertIs(self.session.interpreter.reporting, reporting)
        self.assertTrue(self.session.interpreter.retirement_confirmed)
        load_reporting.assert_called_once_with()
        self.provider.inference.assert_not_called()

    async def test_model_report_explanations_remain_distinct_in_typed_causes(self) -> None:
        """Retain each admitted model report in its typed cause."""

        model_explanations = (
            "The source does not identify a carbon count.",
            "The peak list has no integral for the second signal.",
        )

        rendered_diagnostics = []

        for model_explanation in model_explanations:
            (reporting, load_reporting) = self.captured_session()

            model_endpoint = self.use_interpreter(
                [("report_interpretation_problem", {"explanation": model_explanation})]
            )

            analysis_outcome = await self.prepare_prose()

            self.assertIsInstance(analysis_outcome, AnalysisFailure)
            self.assertIs(FailureCode.INTERPRETATION_FAILED, analysis_outcome.code)
            self.assertIs(self.session.interpreter.reporting, reporting)
            self.assertTrue(model_endpoint.retirement_confirmed)
            self.provider.inference.assert_not_called()
            self.assertEqual(1, len(self.session.interpreter.failures))
            reported_problem = self.session.interpreter.failures[0][1]

            self.assertIsInstance(reported_problem, ModelReportedInterpretationProblem)
            self.assertIsInstance(reported_problem.__cause__, DiagnosticError)

            self.assertEqual(model_explanation, reported_problem.model_summary)

            rendered_diagnostic = render(
                analysis_outcome.error,
                allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.OPERATOR, Sensitivity.INPUT, Sensitivity.EXTERNAL}),
            )

            self.assertIn("The model reported an interpretation problem", rendered_diagnostic)
            self.assertIn(model_explanation, rendered_diagnostic)
            self.assertEqual(1, load_reporting.call_count)
            rendered_diagnostics.append(rendered_diagnostic)
            await self.session.retire()

        self.assertNotEqual(rendered_diagnostics[0], rendered_diagnostics[1])
        self.assertIn("carbon count", rendered_diagnostics[0])
        self.assertIn("integral", rendered_diagnostics[1])

        self.start_session(settings())

        accepted_endpoint = self.use_interpreter(
            [
                (
                    "submit_input",
                    {"formula": "CH4", "peaks": {"h": [[1, 4, "s"]]}},
                )
            ]
        )

        prepared_analysis = await self.prepare_prose()
        analysis_outcome = await self.session.execute(prepared_analysis, report_condition=self.condition)

        self.assertIsInstance(analysis_outcome, AnalysisSuccess)
        self.assertTrue(accepted_endpoint.retirement_confirmed)
        self.provider.inference.assert_awaited_once()

    async def test_default_reporting_omits_external_report_text_but_keeps_failure_type(self) -> None:
        """Keep the typed failure when default policy excludes report text."""
        reporting = settings(allow_external=False)

        self.start_session(reporting)
        model_explanation = "DEFAULT_EXTERNAL_REPORT_CANARY"
        model_endpoint = self.use_interpreter([("report_interpretation_problem", {"explanation": model_explanation})])

        analysis_outcome = await self.prepare_prose()

        self.assertIsInstance(analysis_outcome, AnalysisFailure)
        self.assertIs(FailureCode.INTERPRETATION_FAILED, analysis_outcome.code)
        self.assertIs(reporting, analysis_outcome.reporting)
        self.assertTrue(model_endpoint.retirement_confirmed)
        self.provider.inference.assert_not_called()

        rendered_diagnostic = render(
            analysis_outcome.error,
            allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.OPERATOR, Sensitivity.INPUT, Sensitivity.EXTERNAL}),
        )

        self.assertNotIn(model_explanation, rendered_diagnostic)
        self.assertIn("ModelReportedInterpretationProblem", rendered_diagnostic)
        self.assertIn("function='dispatch'", rendered_diagnostic)

    async def test_successor_reads_model_report_only_through_history_tool(self) -> None:
        explanation = "The carbon count is missing from the source."

        self.start_session(settings())
        first = ScriptedEndpoint([("report_interpretation_problem", {"explanation": explanation})])

        successor = ScriptedEndpoint(
            [
                ("read_interpretation_records", {"records": [{"ref": "record-1"}]}),
                ("submit_input", {"formula": "CH4", "peaks": {"h": [[1, 4, "s"]]}}),
            ]
        )

        self.use_interpreters((first, successor))

        outcome = await self.prepare_prose()

        self.assertIsInstance(outcome, PreparedAnalysis)
        self.assertEqual(1, len(self.session.interpreter.failures))
        original = self.session.interpreter.failures[0][1]

        self.assertIsInstance(original, ModelReportedInterpretationProblem)
        self.assertEqual(explanation, original.model_summary)
        self.assertEqual(2, len(successor.requests))
        self.assertNotIn(explanation, str(successor.requests[0]))
        self.assertIn("unverified_interpretation_problem", str(successor.requests[0]))
        self.assertIn(explanation, str(successor.requests[1]))
        self.assertTrue(first.retirement_confirmed)
        self.assertTrue(successor.retirement_confirmed)

    async def test_job_service_keeps_report_in_one_job_then_starts_next(self) -> None:
        """Persist the permitted refusal explanation before the following Job starts."""
        import asyncio
        from contextlib import AsyncExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from provider_core.api_config import ApiPublicationMaterial
        from provider_core.attempt_record import TerminalOperation
        from provider_core.delivery_client import DeliveryEndpoint
        from provider_core.delivery_store import DeliveryQueue, QueueLimits
        from provider_core.execution import ConditionRecovery, ObservationRecovery
        from provider_core.interpreter_settings import ManagedInterpreter
        from provider_core.job_service import HostFailurePolicy, JobOffering, JobService, JobServicePolicy
        from provider_core.ownership import LiveAttemptLimits
        from provider_core.shared_delivery_client import SharedDeliveryClient
        from provider_core.shared_delivery_ipc import SharedDeliveryInbox, SharedDeliverySocket
        from provider_core.validation.upstream.nmr.v1.attempt_request import read_complete_body, read_fail_body
        from provider_core.validation.upstream.nmr.v1.hello import AnalysisOffering

        explanation = "The source does not state a carbon count."
        final_explanation = "The source still omits the carbon count."
        inputs = {"job:refusal": b"Explain this proton spectrum."}
        acknowledgements = []
        failures = []
        stopped = asyncio.Event()
        kind = "chefnmr2"
        provider_ref = "provider:chefnmr2"
        origin = "https://api.example.test"
        identity = SigningIdentity(origin, "credential:fixture", Ed25519PrivateKey.generate())

        api = JobHistoryAPI(identity, provider_ref, kind, inputs)
        started = api.started
        api_calls = api.calls

        private_key = identity.private_key

        credential = (
            json
            .dumps(
                {
                    "schema_id": "nmr.provider.private_signing_credential.v1",
                    "profile": "dev-local",
                    "principal_ref": provider_ref,
                    "credential_ref": identity.credential_ref,
                    "algorithm": "ed25519",
                    "public_key_spki_der_b64": b64encode(
                        private_key
                        .public_key()
                        .public_bytes(
                            serialization.Encoding.DER,
                            serialization.PublicFormat.SubjectPublicKeyInfo,
                        )
                    ).decode("ascii"),
                    "private_key_pkcs8_pem": private_key
                    .private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.NoEncryption(),
                    )
                    .decode("ascii"),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            .encode()
            + b"\n"
        )

        publication = ApiPublicationMaterial(origin, "dev-local", "dev-local", provider_ref, 1, 1, credential, None)

        reporting_configuration = settings().as_config()

        reporting_configuration["diagnostics"]["job"].append("external")
        reporting = ReportingSettings.from_config(reporting_configuration)

        refusal_endpoint = ScriptedEndpoint([("report_interpretation_problem", {"explanation": explanation})])

        successor_endpoint = ScriptedEndpoint(
            [
                ("read_interpretation_records", {"records": [{"ref": "record-1"}]}),
                ("report_interpretation_problem", {"explanation": final_explanation}),
            ]
        )

        (host, science) = await self.use_scientific_call()

        async def observe_exit(*, wait_seconds):
            await asyncio.wait_for(stopped.wait(), timeout=wait_seconds)

        host.observe_exit = observe_exit

        def new_session():
            first_job = ("opened" not in new_session.__dict__)
            new_session.opened = True

            def new_interpreter(*, reporting):
                if not first_job:
                    raise AssertionError("The next typed Job must not initialize an interpreter")

                return ManagedInterpreter(
                    (refusal_endpoint, successor_endpoint),
                    interpretation_budget_seconds=5,
                    reject_combined_messages_and_tools_over_bytes=32768,
                    end_model_visit_after_turns=4,
                    end_model_visit_after_rejections=3,
                    total_http_attempts_per_turn=1,
                    connection_timeout_seconds=1,
                    retain_history_up_to_bytes=32768,
                    retain_history_up_to_records=8,
                    secrets=(),
                    reporting=reporting,
                )

            return Session(self.provider, new_interpreter=new_interpreter, load_reporting=lambda: reporting)

        def accepted(item):
            if item.job_ref == "job:refusal":
                self.assertIs(TerminalOperation.FAIL, item.operation)

                (code, _message, diagnostic) = read_fail_body(
                    item.body,
                    execution_attempt_ref=item.execution_attempt_ref
                )

                self.assertEqual(FailureCode.INTERPRETATION_FAILED.value, code)
                self.assertIsNotNone(diagnostic)
                acknowledgements.append((item.job_ref, item.execution_attempt_ref, "fail"))
                inputs["job:next"] = b'{"formula":"CH4","peaks":{"h":[[1,4,"s"]]}}'
            else:
                self.assertEqual("job:next", item.job_ref)
                self.assertIs(TerminalOperation.COMPLETE, item.operation)
                (_, result) = read_complete_body(item.body, execution_attempt_ref=item.execution_attempt_ref)

                self.assertTrue(result)
                acknowledgements.append((item.job_ref, item.execution_attempt_ref, "complete"))
                stopped.set()

        with TemporaryDirectory() as temporary:
            root = Path(temporary)

            (root / "queue").mkdir(mode=0o700)

            async with AsyncExitStack() as owners:
                queue = DeliveryQueue(root / "queue", limits=QueueLimits(8, 1048576, 8, 1048576))

                owners.callback(queue.close)
                socket_path = root / "delivery.sock"

                inbox = SharedDeliveryInbox(
                    queue,
                    SharedDeliverySocket(socket_path, None),
                    request_seconds=2,
                    on_accepted=accepted,
                    on_failure=lambda cause, _context: failures.append(cause),
                )

                await inbox.start()
                owners.push_async_callback(inbox.close)

                announcement = AnalysisOffering(kind, "ChefNMR2 history handoff")

                service = JobService(
                    provider_ref=provider_ref,
                    offerings=(JobOffering(announcement, host, "chefnmr2", "fixture", new_session),),
                    host_failure_policy=HostFailurePolicy.STOP,
                    limits=LiveAttemptLimits(4, 1048576, 16777216, 16777216),
                    display_name="ChefNMR2",
                    description="Fixture provider",
                    policy=JobServicePolicy(0.01, 3600, 0.01, 0.01, 2),
                    allowed_job_states=frozenset({"open"}),
                    delivery_retry_initial_seconds=0.01,
                    delivery_retry_max_seconds=0.02,
                    observation_recovery=ObservationRecovery(5, 1, JobService.retry_notice, JobService.recovery_notice),
                    condition_recovery=ConditionRecovery(5, 1, JobService.retry_notice, JobService.recovery_notice),
                    new_hello_retry_policy=lambda _api: lambda failure: (
                        _
                        for _ in ()
                    ).throw(failure),
                    on_hello_accepted=None,
                    pre_start_delay_seconds=None,
                    new_api=api.new_api,
                    new_delivery=lambda: SharedDeliveryClient(
                        DeliveryEndpoint(origin, provider_ref, socket_path),
                        publication,
                        exchange_seconds=1,
                        retirement_seconds=1,
                    ),
                    stopping=stopped,
                    execution_stopping=stopped,
                    diagnostic_secrets=(),
                    reporting=reporting,
                )

                try:
                    async with asyncio.timeout(5):
                        await service.serve()
                except TimeoutError:
                    self.fail(
                        f"The next Job did not settle; {acknowledgements=}; {started=}; "
                        f"{api_calls[-10:]=}; {inputs=}; {failures=}"
                    )

                self.assertEqual(["job:refusal", "job:next"], [receipt[0] for receipt in acknowledgements])
                self.assertEqual(["fail", "complete"], [receipt[2] for receipt in acknowledgements])
                self.assertEqual(2, len({receipt[1] for receipt in acknowledgements}))
                self.assertEqual(1, len(refusal_endpoint.requests))
                self.assertEqual(2, len(successor_endpoint.requests))
                initial_successor = json.dumps(successor_endpoint.requests[0])
                history_read = json.dumps(successor_endpoint.requests[1])

                self.assertNotIn(explanation, initial_successor)
                self.assertIn("unverified_interpretation_problem", initial_successor)
                self.assertIn(explanation, history_read)
                self.assertTrue(refusal_endpoint.retirement_confirmed)
                self.assertTrue(successor_endpoint.retirement_confirmed)
                self.assertTrue(service.shutdown_ready)
                self.assertEqual(1, science.calls)
                self.assertEqual([], failures)

                queue.close()
                queue = DeliveryQueue(root / "queue", limits=QueueLimits(8, 1048576, 8, 1048576))

                owners.callback(queue.close)

                self.assertEqual(
                    {"job:refusal": "fail", "job:next": "complete"},
                    {
                        queued_outcome["job_ref"]: queued_outcome["operation"]
                        for queued_outcome in queue.inventory(origin, provider_ref)
                    },
                )

                refusal_outcome = queue.next_pending(origin, provider_ref)

                self.assertIsNotNone(refusal_outcome)
                self.assertEqual("job:refusal", refusal_outcome.job_ref)
                self.assertEqual(started["job:refusal"], refusal_outcome.execution_attempt_ref)

                (failure_code, failure_message, failure_diagnostic) = read_fail_body(
                    refusal_outcome.body,
                    execution_attempt_ref=refusal_outcome.execution_attempt_ref,
                )

                self.assertEqual(FailureCode.INTERPRETATION_FAILED.value, failure_code)
                self.assertIn(final_explanation, failure_message)
                self.assertNotIn(explanation, failure_message)
                self.assertIsNotNone(failure_diagnostic)
                error_types = {node["error_type"] for node in failure_diagnostic["nodes"]}

                self.assertIn("ModelReportedInterpretationProblem", error_types)
                self.assertIn("DiagnosticError", error_types)
                self.assertNotIn(explanation, json.dumps(failure_diagnostic))
                self.assertNotIn(final_explanation, json.dumps(failure_diagnostic))
                persisted_failure_text = json.dumps(json.loads(refusal_outcome.body))
                private_key_text = json.loads(credential)["private_key_pkcs8_pem"]

                self.assertNotIn("BEGIN PRIVATE KEY", persisted_failure_text)
                self.assertNotIn(json.dumps(private_key_text)[1:-1], persisted_failure_text)
                self.assertNotIn(json.dumps(credential.decode())[1:-1], persisted_failure_text)
                self.assertFalse(any(path.endswith(("/complete", "/fail")) for (_method, path, _body) in api_calls))

    async def test_configured_secret_is_not_retained_or_sent_to_successor(self) -> None:
        configured_key = "known-interpreter-key"
        explanation = f"The source lacks a peak; {configured_key}"

        self.start_session(settings(), diagnostic_secrets=(configured_key,))
        first = ScriptedEndpoint([("report_interpretation_problem", {"explanation": explanation})])

        successor = ScriptedEndpoint(
            [
                ("read_interpretation_records", {"records": [{"ref": "record-1"}]}),
                ("submit_input", {"formula": "CH4", "peaks": {"h": [[1, 4, "s"]]}}),
            ]
        )

        self.use_interpreters((first, successor), secrets=(configured_key,))

        outcome = await self.prepare_prose()

        self.assertIsInstance(outcome, PreparedAnalysis)
        self.assertEqual(2, len(successor.requests))
        self.assertNotIn(configured_key, str(successor.requests[0]))
        self.assertNotIn(configured_key, str(successor.requests[1]))
        self.assertIn("unavailable", str(successor.requests[1]))
        self.assertTrue(first.retirement_confirmed)
        self.assertTrue(successor.retirement_confirmed)

    async def test_malformed_problem_report_is_correctable_and_next_session_succeeds(self) -> None:
        """Reject malformed reports and let each corrected Session continue."""

        malformed_reports = (
            ({"explanation": ""}, True),
            ({"explanation": " \t "}, True),
            ({"explanation": "\0"}, True),
            ({"explanation": 7}, False),
            ({"explanation": "unexpected", "extra": "field"}, False),
            ({"unexpected": "missing explanation"}, False),
        )

        for (malformed_report, schema_rejects_explanation) in malformed_reports:
            (reporting, _) = self.captured_session()

            correcting_endpoint = self.use_interpreter(
                [
                    ("report_interpretation_problem", malformed_report),
                    (
                        "submit_input",
                        {"formula": "C2H6", "peaks": {"c": [10, 10], "h": [[1, 3, "s"], [2, 3, "s"]]}},
                    ),
                ]
            )

            prepared_analysis = await self.prepare_prose()

            self.assertIsInstance(
                prepared_analysis,
                PreparedAnalysis,
                render(
                    prepared_analysis.error,
                    allowed=frozenset(
                        {Sensitivity.PUBLIC, Sensitivity.OPERATOR, Sensitivity.INPUT, Sensitivity.EXTERNAL}
                    ),
                )
                if isinstance(prepared_analysis, AnalysisFailure)
                else "",
            )

            self.assertEqual(2, len(correcting_endpoint.requests))
            self.assertTrue(correcting_endpoint.retirement_confirmed)
            self.assertIs(self.session.interpreter.reporting, reporting)
            self.provider.inference.assert_not_called()

            tool_definition = next(
                tool
                for tool in correcting_endpoint.tool_definitions
                if tool["function"]["name"] == "report_interpretation_problem"
            )

            report_schema = tool_definition["function"]["parameters"]
            explanation_schema = report_schema["properties"]["explanation"]

            self.assertEqual("string", explanation_schema["type"])
            self.assertEqual(1, explanation_schema["minLength"])
            self.assertEqual(["explanation"], report_schema["required"])
            self.assertFalse(report_schema["additionalProperties"])

            explanation = malformed_report.get("explanation")

            if schema_rejects_explanation:
                self.assertIsNone(re.search(explanation_schema["pattern"], explanation))

            await self.session.retire()

        self.start_session(reporting)

        accepted_endpoint = self.use_interpreter(
            [
                (
                    "submit_input",
                    {"formula": "CH4", "peaks": {"h": [[1, 4, "s"]]}},
                )
            ]
        )

        prepared_analysis = await self.prepare_prose()
        analysis_outcome = await self.session.execute(prepared_analysis, report_condition=self.condition)

        self.assertIsInstance(analysis_outcome, AnalysisSuccess)
        self.assertTrue(accepted_endpoint.retirement_confirmed)
        self.provider.inference.assert_awaited_once()

    async def test_model_failure_uses_the_snapshot_and_redacts_captured_secrets(self):
        (reporting, load_reporting) = self.captured_session()
        detail = Sensitive("MODEL_DETAIL_CANARY", Sensitivity.OPERATOR)
        remote = Sensitive("EXTERNAL_DETAIL_CANARY", Sensitivity.EXTERNAL)
        policy_value = Sensitive("unlabelled-policy-value", Sensitivity.OPERATOR)
        diagnostic = snapshot(DiagnosticError(t"Model failed: {detail=}; {remote=}; {policy_value=}"))
        self.provider.inference.return_value = ElucidationBatchResult(replies=[ModelFailure(diagnostic)])
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {"h": [[1, 4, "s"]]}})

        with patch.object(ReportingSettings, "load", side_effect=AssertionError("No ambient settings read")):
            outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(outcome.reporting, reporting)
        self.assertEqual(diagnostic.occurrence, outcome.error.occurrence)

        rendered = render(
            outcome.error,
            allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.OPERATOR, Sensitivity.INPUT, Sensitivity.EXTERNAL}),
        )

        self.assertIn("MODEL_DETAIL_CANARY", rendered)
        self.assertIn("EXTERNAL_DETAIL_CANARY", rendered)
        self.assertIn("[redacted]", rendered)
        self.assertNotIn("unlabelled-policy-value", rendered)
        load_reporting.assert_called_once_with()
        self.provider.inference.assert_awaited_once()


class NamespaceReportingTests(unittest.TestCase):
    def test_chef_events_use_the_namespace_floor_without_dependency_info(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                textwrap.dedent('''
                import logging
                from application import log
                from provider_core.diagnostic_reporting import ReportingSettings
                from provider_core.diagnostic_text import configure_logging
                settings = ReportingSettings.from_config({
                    "logging": {"level": "WARNING", "namespaces": {"application": "INFO"}},
                    "diagnostics": {},
                })
                configure_logging(settings.logging_level_name, namespaces=settings.logging_namespaces)
                log.info("CHEF_INFO_VISIBLE")
                log.debug("CHEF_DEBUG_HIDDEN")
                dependency = logging.getLogger("unrelated_dependency")
                dependency.setLevel(logging.DEBUG)
                dependency.info("DEPENDENCY_INFO_HIDDEN")
                dependency.warning("DEPENDENCY_WARNING_VISIBLE")
            '''),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        self.assertEqual(0, completed.returncode, completed.stderr)
        self.assertIn("CHEF_INFO_VISIBLE", completed.stderr)
        self.assertIn("DEPENDENCY_WARNING_VISIBLE", completed.stderr)
        self.assertNotIn("HIDDEN", completed.stderr)
        self.assertEqual("", completed.stdout)
