"""Adversarial provider behavior through the SDK adapter."""

import asyncio
import gc
from copy import deepcopy
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from nmr_diagnostics import DiagnosticCodec, DiagnosticError, Sensitive, Sensitivity, render, sensitivity, snapshot
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, AnalysisSuccess
from provider_core.api_errors import ApiFailure
from provider_core.chat_errors import ChatFailed
from provider_core.hello_publisher import HelloPublisher, fixed_hello_retry_policy
from provider_core.lifetime import ProviderLifetime
from provider_core.payload import JsonDataclassCodec, PayloadRejected
from provider_core.process_call import ProcessCall
from provider_core.scientific import HostedContribution
from provider_core.scientific_call import ErrorPolicy
from provider_core.transport import HttpResponse
from provider_core.validation.upstream.nmr.v1.hello import AnalysisOffering, HelloAccepted
import application as application_module
import provider as provider_module
from application import Session, ElucidationReport, FailureCode
from binding import Inference
from wire import ElucidationBatch, ElucidationBatchResult, ElucidationRequest, ModelFailure, Peaks
import main as provider_main
from provider import open_provider as configured_provider
from provider_fixtures import ProviderCase


class ProviderLifetimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_refused_hello_failure_retires_exchange_and_escapes_unchanged(self):
        failure = ApiFailure("hello", "fixture publication refused")

        api = SimpleNamespace(
            publish_hello=AsyncMock(side_effect=failure),
            retire=AsyncMock(),
            can_refresh_hello=Mock(return_value=False),
        )

        publisher = HelloPublisher(
            api,
            provider_ref="provider:fixture",
            display_name="ChefNMR2",
            description="fixture",
            offerings=lambda: (),
            stopping=asyncio.Event(),
            retry_policy=fixed_hello_retry_policy(api, retry_seconds=30),
        )

        with self.assertRaises(ApiFailure) as caught:
            await publisher.refresh()

        self.assertIs(caught.exception, failure)
        api.can_refresh_hello.assert_called_once_with(failure)
        api.publish_hello.assert_awaited_once()
        api.retire.assert_awaited_once_with(owner=publisher)

    async def test_authorized_hello_retry_uses_same_api_and_current_snapshot(self):
        failure = ApiFailure("hello", "fixture transient timeout")
        first = AnalysisOffering("first", "First offering")
        replacement = AnalysisOffering("replacement", "Current offering")
        receipt = HelloAccepted("provider:fixture", datetime(2026, 1, 1, tzinfo=UTC))
        snapshots = [(first,)]
        sent = []
        retired = False

        async def publish_hello(**request):
            sent.append(request["analysis_offerings"])
            self.assertIs(request["owner"], publisher)

            if len(sent) == 1:
                raise failure

            return receipt

        async def retire(*, owner):
            nonlocal retired
            self.assertIs(owner, publisher)
            retired = True

        def can_refresh_hello(observed):
            self.assertTrue(retired)
            self.assertIs(observed, failure)

            return True

        api = SimpleNamespace(
            publish_hello=publish_hello,
            retire=retire,
            can_refresh_hello=Mock(side_effect=can_refresh_hello),
        )

        publisher = HelloPublisher(
            api,
            provider_ref="provider:fixture",
            display_name="ChefNMR2",
            description="fixture",
            offerings=lambda: snapshots[0],
            stopping=asyncio.Event(),
            retry_policy=fixed_hello_retry_policy(api, retry_seconds=30),
        )

        async def retry_wait(seconds, *, minimum_delay_seconds):
            self.assertEqual(seconds, 30)
            self.assertIsNone(minimum_delay_seconds)
            snapshots[0] = (replacement,)

            return False

        self.assertIs(await publisher.refresh(retry_wait=retry_wait), receipt)
        self.assertEqual(sent, [(first,), (replacement,)])
        api.can_refresh_hello.assert_called_once_with(failure)
        self.assertTrue(retired)

    async def test_exclusion_remains_through_service_and_model_cleanup(self):
        for failing_phase in (None, "policy", "execution", "model_start", "service", "model_cleanup"):
            with self.subTest(failing_phase=failing_phase), TemporaryDirectory() as directory:
                root = Path(directory)
                lifetime = ProviderLifetime(root)
                failure = RuntimeError("fixture unsettled cleanup")
                phases = []
                diagnostic_secrets = ("configured-interpreter-secret",)

                if failing_phase == "model_start":
                    operator_path = Sensitive("/private/startup-checkpoint", Sensitivity.OPERATOR)
                    observed_detail = Sensitive(diagnostic_secrets[0], Sensitivity.OPERATOR)
                    source = Sensitive("UNADMITTED-SOURCE-CANARY", Sensitivity.INPUT)

                    failure.__cause__ = DiagnosticError(
                        t"Cannot start the model: {operator_path=}; {observed_detail=}; {source=}."
                    )

                    occurrence = snapshot(failure.__cause__).occurrence

                def observe_exclusion(phase):
                    phases.append(phase)

                    with self.assertRaises(BlockingIOError):
                        ProviderLifetime(root).open()

                    if failing_phase == phase:
                        raise failure

                @asynccontextmanager
                async def started_provider(deployment):
                    observe_exclusion("model_start")

                    try:
                        yield SimpleNamespace(inference=SimpleNamespace(host=object()), batches=nullcontext())
                    finally:
                        observe_exclusion("model_cleanup")

                def open_provider(deployment, *, load_reporting):
                    if failing_phase == "execution":
                        return configured_provider(deployment, load_reporting=load_reporting)

                    return started_provider(deployment)

                async def serve():
                    observe_exclusion("service")

                config = root / "provider.toml"

                config.write_text(
                    f'''
[logging]
level = "INFO"
[diagnostics]
operator = ["public", "operator"]
[api]
[interpreter]
directory = "/fixture/interpreters"
[interpreter.policy]
[interpreter.transport]
[shared]
project = "test-delivery"
gid = 1000
[execution]
backend = "invalid-fixture-backend"
[offering]
analysis_kind = "mol_from_1h_13c_formula"
n_samples = 8
seed = 0
[service]
lifetime_directory = {json.dumps(str(root))}
maximum_preparations = 2
allowed_job_states = ["open"]
[service.limits]
maximum_attempts = 4
maximum_control_bytes = 524288
maximum_pending_terminal_bytes = 524288
maximum_input_bytes = 262144
[service.policy]
feed_seconds = {0 if failing_phase == "policy" else 1}
hello_seconds = 60
observation_seconds = 1
drain_retry_seconds = 2
settle_seconds = 2
[service.delivery_retry]
initial_seconds = 1
max_seconds = 2
[service.observation_recovery]
gap_seconds = 10
backoff_max_seconds = 2
[service.condition_recovery]
window_seconds = 10
backoff_max_seconds = 2
''',  # machine-string: TOML fixture values must retain their configuration syntax.
                    encoding="utf-8",
                )

                interpreter_settings = SimpleNamespace(
                    new_interpreter=Mock(),
                    diagnostic_secrets=diagnostic_secrets,
                    services=(
                        SimpleNamespace(retry_seconds=4.0),
                        SimpleNamespace(retry_seconds=1.5),
                    ),
                )

                service = SimpleNamespace(serve=serve)

                reporting = (
                    self.assertLogs("provider_core.job_service", level="ERROR")
                    if failing_phase == "model_start"
                    else nullcontext()
                )

                try:
                    with (
                        reporting as startup_report,
                        patch.object(provider_main.ProviderClients, "from_config", return_value=Mock()),
                        patch.object(provider_main, "read_interpreter_endpoints", return_value=()),
                        patch.object(
                            provider_main.InterpreterSettings,
                            "from_config",
                            return_value=interpreter_settings
                        ),
                        patch("provider_core.job_service.termination_signals", return_value=nullcontext()),
                        patch.object(provider_main, "ProviderLifetime", return_value=lifetime),
                        patch.object(application_module, "open_provider", open_provider),
                        patch("provider_core.job_service.JobService", return_value=service) as job_service,
                    ):
                        if failing_phase in ("policy", "execution"):
                            with self.assertRaises(ValueError):
                                await provider_main.serve(config=config)
                        elif failing_phase is None:
                            await provider_main.serve(config=config)
                            service_arguments = job_service.call_args.kwargs

                            self.assertEqual(service_arguments["diagnostic_secrets"], diagnostic_secrets)
                            self.assertEqual(service_arguments["display_name"], "ChefNMR2")
                            self.assertIsNot(service_arguments["execution_stopping"], service_arguments["stopping"])
                            self.assertEqual(service_arguments["allowed_job_states"], frozenset({"open"}))
                            self.assertEqual(service_arguments["delivery_retry_initial_seconds"], 1)
                            self.assertEqual(service_arguments["delivery_retry_max_seconds"], 2)
                            self.assertEqual(service_arguments["observation_recovery"].gap_seconds, 10)
                            self.assertEqual(service_arguments["condition_recovery"].window_seconds, 10)
                            retry_factory = service_arguments["new_hello_retry_policy"]
                            hello_api = SimpleNamespace(can_refresh_hello=Mock(return_value=True))
                            hello_failure = ApiFailure("hello", "fixture transient timeout")

                            self.assertEqual(retry_factory(hello_api)(hello_failure), 2)
                            hello_api.can_refresh_hello.assert_called_once_with(hello_failure)
                            self.assertIsNone(service_arguments["on_hello_accepted"])
                            self.assertIsNone(service_arguments["pre_start_delay_seconds"])
                            (offering,) = service_arguments["offerings"]

                            self.assertEqual(offering.consumer_id, "chefnmr2")
                            delay = offering.input_pre_start_delay_seconds

                            self.assertIsNotNone(delay)
                            self.assertEqual(delay(b'{"formula":'), 0.0)
                            self.assertEqual(delay(b"[invalid wrapper"), 0.0)
                            self.assertEqual(delay(b'  {"formula":"CH4"}'), 0.0)
                            self.assertEqual(delay("\u2003\tFind the molecular formula".encode()), 1.5)
                            self.assertEqual(delay(b"17"), 1.5)
                            interpreter_settings.services[1].retry_seconds = 0.0

                            self.assertEqual(delay(b"Find the molecular formula"), 0.0)
                            session = offering.new_session()

                            self.assertIs(session.new_interpreter, interpreter_settings.new_interpreter)
                            self.assertIs(session.provider.inference.host, offering.host)
                            self.assertIsNot(session, offering.new_session())
                        else:
                            with self.assertRaises(RuntimeError) as caught:
                                await provider_main.serve(config=config)

                            self.assertIs(caught.exception, failure)

                    if failing_phase == "model_start":
                        operator_text = "\n".join(startup_report.output)

                        self.assertIn(operator_path.value, operator_text)
                        self.assertIn(occurrence, operator_text)
                        self.assertNotIn(diagnostic_secrets[0], operator_text)
                        self.assertNotIn(source.value, operator_text)
                        job_service.assert_not_called()

                    expected = ["model_start", "service", "model_cleanup"]

                    if failing_phase in ("policy", "execution"):
                        expected = []
                    elif failing_phase == "model_start":
                        expected = ["model_start"]

                    self.assertEqual(expected, phases)

                    if failing_phase in ("policy", "execution"):
                        self.assertFalse((root / ".checkpoint-owner.lock").exists())

                    if failing_phase in (None, "policy", "execution"):
                        ProviderLifetime(root).open().close()
                    else:
                        with self.assertRaises(BlockingIOError):
                            ProviderLifetime(root).open()
                finally:
                    lifetime.close()


class ProviderAdversarialTests(ProviderCase):
    async def test_foreign_prepared_input_does_not_render_or_start_science(self):
        class UnownedInput:
            def __repr__(self):
                raise AssertionError("An unowned input must not be rendered")

        for prepared in (None, UnownedInput()):
            with self.assertRaises(ValueError):
                await self.session.execute(prepared, report_condition=self.condition)

        self.provider.inference.assert_not_called()

    async def test_reused_prepared_input_does_not_replay_science(self):
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})

        await self.session.execute(prepared, report_condition=self.condition)

        with self.assertRaises(ValueError):
            await self.session.execute(prepared, report_condition=self.condition)

        self.provider.inference.assert_awaited_once()

    async def test_job_cannot_override_the_deployment_sample_budget(self):
        outcome = await self.prepare_input({"formula": "CH4", "peaks": {}, "n_samples": 1000000})

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.INVALID_INPUT, outcome.code)
        self.provider.inference.assert_not_called()

    async def test_malformed_json_does_not_fall_back_to_prose(self):
        instructions = self.verified_input(b'{"formula":')
        outcome = await self.session.prepare(self.acknowledged, instructions, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.INVALID_INPUT, outcome.code)
        self.new_interpreter.assert_not_called()
        self.provider.inference.assert_not_called()

    async def test_model_problem_does_not_become_a_scientific_input_rejection(self):
        endpoint = self.use_interpreter([("report_interpretation_problem", {"explanation": "No molecular formula"})])
        outcome = await self.prepare_prose()

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.INTERPRETATION_FAILED, outcome.code)
        self.assertTrue(endpoint.retirement_confirmed)
        self.provider.inference.assert_not_called()

    async def test_exhausted_endpoint_does_not_start_science_or_claim_invalid_input(self):
        endpoint = self.use_interpreter([])
        endpoint.complete = AsyncMock(side_effect=ChatFailed("http_status", "Endpoint refused the request"))
        outcome = await self.prepare_prose()

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.INTERPRETATION_FAILED, outcome.code)
        self.assertTrue(endpoint.retirement_confirmed)
        self.provider.inference.assert_not_called()

    async def test_interpreter_failure_retains_its_shared_cause(self):
        secret = "fixture-unlabelled-credential"
        endpoint = self.use_interpreter([])

        response = HttpResponse(
            status=503,
            headers=((b"x-request-id", b"fixture-endpoint-request"),),
            body=b"PRIVATE-ENDPOINT-BODY-" + secret.encode(),
        )

        endpoint.complete = AsyncMock(
            side_effect=ChatFailed("http_status", "Endpoint refused " + secret, response=response)
        )

        outcome = await self.prepare_prose()
        encoded = outcome.evidence.content.decode()

        self.assertIs(FailureCode.INTERPRETATION_FAILED, outcome.code)
        self.assertEqual(DiagnosticCodec.format, outcome.evidence.schema_id)
        self.assertEqual(outcome.error, DiagnosticCodec().decode(outcome.evidence.content))
        self.assertIn("ChatFailed", encoded)
        self.assertNotIn(secret, encoded)
        self.assertNotIn("Endpoint refused", encoded)
        self.assertNotIn("PRIVATE-ENDPOINT-BODY", encoded)
        operator_view = render(outcome.error, allowed=frozenset({Sensitivity.OPERATOR}))

        self.assertIn("http_status", operator_view)
        self.assertIn("503", operator_view)
        self.assertIn("fixture-endpoint-request", operator_view)
        self.assertTrue(endpoint.retirement_confirmed)

    async def test_model_cause_reaches_outcome_through_batch_wire_without_private_input(self):
        def failed_model(*args, **kwargs):
            private_local = "PRIVATE-FRAME-LOCAL"

            try:
                raise ValueError(
                    "token=hidden-token"  # machine-string: Native error fixture contains credential grammar whose bytes must be omitted.
                )
            except ValueError as error:
                (expected_points, received_points) = (1000, 750)

                with sensitivity(Sensitivity.INPUT):
                    raise DiagnosticError(
                        t"Cannot reconstruct this spectrum: {expected_points=} but {received_points=}."
                    ) from error

        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)
        worker.model = SimpleNamespace(elucidate=failed_model)

        batch = ElucidationBatch(
            [ElucidationRequest(formula="CH4", peaks=Peaks(c=[123.456, 234.567]), n_samples=8, seed=0)]
        )

        codec = JsonDataclassCodec(format="test.failure_batch.v1", value_type=ElucidationBatchResult)

        with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
            encoded = codec.encode(worker.elucidate_batch(batch=batch))

        decoded = codec.decode(encoded).replies[0]

        self.assertEqual("DiagnosticError", decoded.diagnostic.error_type)
        self.assertEqual("ValueError", decoded.diagnostic.cause.error_type)
        self.assertTrue(decoded.diagnostic.locations)

        self.provider.inference.return_value = codec.decode(encoded)
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {"c": [123.456, 234.567]}})

        outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIs(FailureCode.MODEL_FAILED, outcome.code)
        self.assertEqual(DiagnosticCodec.format, outcome.evidence.schema_id)
        self.assertEqual(decoded.diagnostic.occurrence, outcome.error.occurrence)
        self.assertEqual(outcome.error, DiagnosticCodec().decode(outcome.evidence.content))
        input_view = render(outcome.error, allowed=frozenset({Sensitivity.INPUT}))
        operator_view = render(outcome.error, allowed=frozenset({Sensitivity.INPUT, Sensitivity.OPERATOR}))

        self.assertIn("1000", input_view)
        self.assertIn("750", input_view)
        self.assertIn("failed_model", operator_view)
        self.assertIn("test_provider.py", operator_view)
        self.provider.inference.assert_awaited_once()

        for secret in ("hidden-token", "CH4", "123.456", "234.567", "PRIVATE-FRAME-LOCAL"):
            self.assertNotIn(secret, encoded.decode())
            self.assertNotIn(secret, outcome.evidence.content.decode())
            self.assertNotIn(secret, input_view)
            self.assertNotIn(secret, operator_view)

        await self.session.retire()

    async def test_revocation_during_interpretation_prevents_accepting_a_proposal(self):
        endpoint = self.use_interpreter([("submit_input", {"formula": "CH4", "peaks": {}})])
        complete = endpoint.complete

        async def revoke_before_reply(*args, **kwargs):
            self.condition.require_execution.side_effect = PermissionError("Job permission revoked")

            return await complete(*args, **kwargs)

        endpoint.complete = revoke_before_reply

        with self.assertRaises(PermissionError):
            await self.prepare_prose()

        self.assertTrue(endpoint.retirement_confirmed)
        self.provider.inference.assert_not_called()

    async def test_cancellation_retires_interpreter_without_starting_science(self):
        endpoint = self.use_interpreter([])
        started = asyncio.Event()

        async def held_completion(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        endpoint.complete = held_completion
        preparation = asyncio.create_task(self.prepare_prose())

        await asyncio.wait_for(started.wait(), timeout=2)
        preparation.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await preparation

        await self.session.retire()

        self.assertTrue(endpoint.retirement_confirmed)
        self.provider.inference.assert_not_called()

    async def test_model_diagnostic_is_a_failure_for_its_job(self):
        operator_detail = Sensitive("private diagnostic", level=Sensitivity.OPERATOR)
        failure = snapshot(DiagnosticError(t"The model failed: {operator_detail=}."))
        self.provider.inference.return_value = ElucidationBatchResult(replies=[ModelFailure(failure)])
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})
        outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.MODEL_FAILED, outcome.code)
        self.assertNotIn("private diagnostic", outcome.message)
        self.assertEqual(failure.occurrence, outcome.error.occurrence)
        self.assertIn("private diagnostic", render(outcome.error, allowed=frozenset({Sensitivity.OPERATOR})))

        await self.session.retire()

    async def test_missing_batch_reply_is_unresolved_not_a_success(self):
        self.batch_failure = ValueError

        self.provider.inference.return_value = ElucidationBatchResult(replies=[])
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})

        with self.assertRaises(AnalysisOutcomeUnresolved):
            await self.session.execute(prepared, report_condition=self.condition)

    async def test_batch_wire_keeps_order_and_continues_after_model_failure(self):
        first = deepcopy(self.scientific_result)
        last = deepcopy(self.scientific_result)
        first.params = {"seed": 11}
        last.params = {"seed": 22}
        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)

        worker.model = SimpleNamespace(
            elucidate=Mock(side_effect=[asdict(first), ValueError("bad formula"), asdict(last)])
        )

        request_codec = JsonDataclassCodec(format="test.batch_input.v1", value_type=ElucidationBatch)
        reply_codec = JsonDataclassCodec(format="test.batch_reply.v1", value_type=ElucidationBatchResult)

        batch = ElucidationBatch(
            requests=[
                ElucidationRequest(formula="CH4", peaks=Peaks(), n_samples=8, seed=11),
                ElucidationRequest(formula="invalid", peaks=Peaks(), n_samples=8, seed=0),
                ElucidationRequest(formula="C2H6", peaks=Peaks(), n_samples=16, seed=22),
            ],
        )

        with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
            replies = worker.elucidate_batch(batch=request_codec.decode(request_codec.encode(batch)))

        encoded = reply_codec.encode(replies)
        decoded = reply_codec.decode(encoded)

        self.assertEqual(first, decoded.replies[0])
        self.assertEqual(last, decoded.replies[2])
        failure = decoded.replies[1]

        self.assertEqual("ValueError", failure.diagnostic.error_type)
        self.assertEqual(replies.replies[1].diagnostic.occurrence, failure.diagnostic.occurrence)
        self.assertTrue(failure.diagnostic.locations)
        self.assertIn("elucidate_batch", render(failure.diagnostic, allowed=frozenset({Sensitivity.OPERATOR})))

        self.assertNotIn(
            "bad formula",
            render(failure.diagnostic, allowed=frozenset({Sensitivity.INPUT, Sensitivity.OPERATOR}))
        )

        self.assertIn("bad formula", render(failure.diagnostic, allowed=frozenset({Sensitivity.EXTERNAL})))

        self.assertEqual(
            [("CH4", 8, 11), ("invalid", 8, 0), ("C2H6", 16, 22)],
            [
                (call.kwargs["formula"], call.kwargs["n_samples"], call.kwargs["seed"])
                for call in worker.model.elucidate.call_args_list
            ],
        )

        with self.assertRaises(PayloadRejected):
            request_codec.decode(b'{"formula":"CH4","peaks":{}}')

    async def test_result_counts_stay_in_typed_reply_without_worker_log_disclosure(self):
        result = {**asdict(self.scientific_result), "n_valid": 123, "n_samples": 128}
        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)
        worker.model = SimpleNamespace(elucidate=Mock(return_value=result))
        batch = ElucidationBatch([ElucidationRequest(formula="CH4", peaks=Peaks(), n_samples="adaptive", seed=0)])
        codec = JsonDataclassCodec(format="test.result_counts.v1", value_type=ElucidationBatchResult)

        with self.assertLogs("binding", level="INFO") as captured:
            with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
                reply = codec.decode(codec.encode(worker.elucidate_batch(batch=batch))).replies[0]

        self.assertEqual((123, 128), (reply.n_valid, reply.n_samples))
        messages = "\n".join(captured.output)

        self.assertNotIn("123", messages)
        self.assertNotIn("128", messages)
        self.assertIn("adaptive", messages)
        self.assertIn("Batch entry completed", messages)

    async def test_batch_failure_transport_keeps_facts_and_releases_scientific_frames(self):
        """Transport preserves classified evidence; these views do not grant Job access."""

        class ScientificInput:
            pass

        references = []

        def failed_model(*args, **kwargs):
            held_input = ScientificInput()

            references.append(weakref.ref(held_input))
            private_local = "PRIVATE-FRAME-LOCAL"
            (expected_points, received_points) = (1000, 750)
            worker_path = Sensitive("/private/worker-path", level=Sensitivity.OPERATOR)
            secret = Sensitive("hidden-token", level=Sensitivity.SECRET)

            try:
                raise ValueError(
                    "token=hidden-token; CH4; [123.456, 234.567]"  # machine-string: Credentials must be removed; source echoes remain classified EXTERNAL until output selection.
                )
            except ValueError as cause:
                with sensitivity(Sensitivity.INPUT):
                    raise DiagnosticError(
                        t"Cannot reconstruct this spectrum: {expected_points=} but {received_points=}; {worker_path=}; {secret=}."
                    ) from cause

        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)
        worker.model = SimpleNamespace(elucidate=failed_model)

        batch = ElucidationBatch(
            [ElucidationRequest(formula="CH4", peaks=Peaks(c=[123.456, 234.567]), n_samples=8, seed=0)]
        )

        codec = JsonDataclassCodec(format="test.failure_batch.v1", value_type=ElucidationBatchResult)

        with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
            reply = worker.elucidate_batch(batch=batch)

        occurrence = reply.replies[0].diagnostic.occurrence
        encoded = codec.encode(reply)
        evidence = codec.decode(encoded).replies[0].diagnostic

        gc.collect()

        self.assertTrue(references)
        self.assertTrue(all((reference() is None) for reference in references))
        self.assertEqual(occurrence, evidence.occurrence)
        self.assertEqual("DiagnosticError", evidence.error_type)
        self.assertEqual("ValueError", evidence.cause.error_type)
        self.assertTrue(evidence.locations)
        input_view = render(evidence, allowed=frozenset({Sensitivity.INPUT}))
        operator_view = render(evidence, allowed=frozenset({Sensitivity.INPUT, Sensitivity.OPERATOR}))
        external_view = render(evidence, allowed=frozenset({Sensitivity.EXTERNAL}))

        self.assertIn("1000", input_view)
        self.assertIn("750", input_view)
        self.assertNotIn("/private/worker-path", input_view)
        self.assertIn("/private/worker-path", operator_view)
        self.assertIn("failed_model", operator_view)
        self.assertIn("test_provider.py", operator_view)

        for private in ("hidden-token", "PRIVATE-FRAME-LOCAL"):
            self.assertNotIn(private, encoded.decode())
            self.assertNotIn(private, input_view)
            self.assertNotIn(private, operator_view)
            self.assertNotIn(private, external_view)

        for source_echo in ("CH4", "123.456", "234.567"):
            self.assertNotIn(source_echo, input_view)
            self.assertNotIn(source_echo, operator_view)
            self.assertIn(source_echo, external_view)

    async def test_equal_inputs_have_separate_diagnostic_origins(self):
        """Origin filtering precedes recipient access decisions in the SDK."""

        def failed_model(*args, **kwargs):
            (expected_points, received_points) = (1000, 750)

            raise DiagnosticError(t"Cannot reconstruct this spectrum: {expected_points=} but {received_points=}.")

        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)
        worker.model = SimpleNamespace(elucidate=failed_model)
        request = ElucidationRequest(formula="CH4", peaks=Peaks(), n_samples=8, seed=0)
        codec = JsonDataclassCodec(format="test.failure_batch.v1", value_type=ElucidationBatchResult)

        with sensitivity(Sensitivity.INPUT):
            with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
                replies = codec.decode(codec.encode(worker.elucidate_batch(batch=ElucidationBatch([request, request]))))

        (first, second) = (reply.diagnostic for reply in replies.replies)

        self.assertIsNotNone(first.origin)
        self.assertIsNotNone(second.origin)
        self.assertNotEqual(first.origin, second.origin)
        self.assertNotEqual(first.occurrence, second.occurrence)
        input_categories = frozenset({Sensitivity.INPUT})

        self.assertIn("1000", render(first, allowed=input_categories, origins=frozenset({first.origin})))
        self.assertNotIn("1000", render(second, allowed=input_categories, origins=frozenset({first.origin})))

    async def test_cancellation_settles_original_science_and_keeps_model_reusable(self):
        (host, science) = await self.use_scientific_call()

        science.release.clear()
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})

        async with host:
            execution = asyncio.create_task(self.session.execute(prepared, report_condition=self.condition))

            try:
                self.assertTrue(await asyncio.to_thread(science.entered.wait, timeout=2))
                execution.cancel()

                with self.assertRaises(asyncio.CancelledError):
                    await execution

                retiring = asyncio.create_task(self.session.retire())

                await asyncio.sleep(0)

                self.assertFalse(retiring.done())
            finally:
                science.release.set()
                await asyncio.wait_for(retiring, timeout=5)

            with self.assertRaises(asyncio.CancelledError):
                execution.result()

            await self.session.retire()

            self.assertEqual((1, 1), (science.calls, science.closed_analyses))
            self.assertEqual({}, host.analyses)
            self.assertFalse(science.closed)

            self.session = Session(self.provider, new_interpreter=self.new_interpreter)

            prepared = await self.prepare_input({"formula": "C2H6", "peaks": {}})
            outcome = await self.session.execute(prepared, report_condition=self.condition)

            self.assertIsInstance(outcome, AnalysisSuccess)
            self.assertEqual((2, 2), (science.calls, science.closed_analyses))
            await self.provider.batches.close()

        self.assertTrue(science.closed)

    async def test_failed_call_is_unresolved_and_outer_context_retires_model(self):
        (host, science) = await self.use_scientific_call()
        failure = OSError("Scientific call failed")
        self.batch_failure = OSError

        science.failure = failure
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})

        with self.assertRaises(AnalysisOutcomeUnresolved) as raised:
            async with host:
                try:
                    await self.session.execute(prepared, report_condition=self.condition)
                finally:
                    await self.session.retire()

                    with self.assertRaises(OSError):
                        await self.provider.batches.close()

                    self.assertEqual((1, 1), (science.calls, science.closed_analyses))
                    self.assertTrue(science.closed)

        self.assertIs(failure, raised.exception.__cause__)
        self.assertTrue(science.closed)

    async def test_three_participants_share_a_call_and_keep_their_own_results(self):
        (host, science) = await self.use_scientific_call()
        sessions = [Session(self.provider, new_interpreter=self.new_interpreter) for _ in range(3)]
        codec = JsonDataclassCodec(format="chefnmr2.elucidation_report.v1", value_type=ElucidationReport)

        async with host:
            prepared = []

            for (session, formula) in zip(sessions, ("CH4", "CH4", "BAD"), strict=True):
                instructions = self.verified_input(json.dumps({"formula": formula, "peaks": {}}).encode())

                prepared.append(await session.prepare(self.acknowledged, instructions, report_condition=self.condition))

            outcomes = await asyncio.gather(
                *(
                    session.execute(handle, report_condition=self.condition)
                    for (session, handle) in zip(sessions, prepared, strict=True)
                ),
            )

            self.assertEqual(
                [0, 1],
                [
                    codec.decode(outcome.result.content).elucidation.params["batch_index"]
                    for outcome in outcomes[:2]
                ],
            )

            self.assertIsInstance(outcomes[2], AnalysisFailure)
            self.assertIs(FailureCode.MODEL_FAILED, outcomes[2].code)
            self.assertEqual((1, 1), (science.calls, science.closed_analyses))
            self.assertEqual([["CH4", "CH4", "BAD"]], science.batch_inputs)
            await asyncio.gather(*(session.retire() for session in sessions))
            await self.provider.batches.close()


class ProviderAssemblyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.inference = AsyncMock(spec=ProcessCall)

        self.inference.__aenter__.return_value = self.inference
        self.inference.error_policy = ErrorPolicy()
        self.inference._claim_batch = Mock()
        self.inference._release_batch = Mock()

        declared = HostedContribution(
            contribution=None,
            contribution_type=Inference,
            host="fixture",
            allocation_name="fixture",
            requirements=frozenset(),
        )

        self.inference.binding = declared.call(method=Inference.elucidate_batch)

        self.deployment = {
            "execution": {},
            "runner": {},
            "model": {},
            "offering": {},
            "batch": {
                "maximum_entries": 2,
                "collection_seconds": 0.01,
                "maximum_queued_input_bytes": 8192,
                "maximum_entry_input_bytes": 4096,
            },
        }

        settings = self.enterContext(patch.object(provider_module, "ExecutionSettings"))
        settings.return_value.open_process_call.return_value = self.inference

    async def test_manual_scope_starts_process_without_claiming_batch_dispatch(self):
        async with configured_provider(self.deployment) as provider:
            self.assertIs(provider.inference, self.inference)
            self.inference.__aenter__.assert_awaited_once()
            self.inference._claim_batch.assert_not_called()

        self.inference.__aexit__.assert_awaited_once()

    async def test_adapter_failure_retires_the_already_started_process(self):
        failure = ValueError("fixture unsupported batch shape")

        with patch.object(provider_module.BatchCall, "from_dataclass", side_effect=failure):
            with self.assertRaises(ValueError) as caught:
                async with configured_provider(self.deployment):
                    self.fail("Invalid batch adapter must not be yielded")

        self.assertIs(caught.exception, failure)
        self.inference.__aenter__.assert_awaited_once()
        self.assertIs(self.inference.__aexit__.call_args.args[1], failure)
