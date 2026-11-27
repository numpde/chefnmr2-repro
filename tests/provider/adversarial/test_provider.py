"""Adversarial provider behavior through the SDK adapter."""

import asyncio
from copy import deepcopy
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from provider_core.analysis import AnalysisFailure, AnalysisOutcomeUnresolved, AnalysisSuccess
from provider_core.chat_errors import ChatFailed
from provider_core.lifetime import ProviderLifetime
from provider_core.payload import JsonDataclassCodec, PayloadRejected
from provider_core.process_call import ProcessCall
from provider_core.scientific import HostedContribution
from provider_core.scientific_call import ErrorPolicy
import provider as provider_module
from application import Session, ElucidationReport, FailureCode
from binding import Inference
from wire import ElucidationBatch, ElucidationBatchResult, ElucidationRequest, ModelFailure, Peaks
import main as provider_main
from provider import open_provider as configured_provider
from provider_fixtures import ProviderCase


class ProviderLifetimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_exclusion_remains_through_service_and_model_cleanup(self):
        for failing_phase in (None, "policy", "execution", "service", "model_cleanup"):
            with self.subTest(failing_phase=failing_phase), TemporaryDirectory() as directory:
                root = Path(directory)
                lifetime = ProviderLifetime(root)
                failure = RuntimeError("fixture unsettled cleanup")
                phases = []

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

                def open_provider(deployment):
                    if failing_phase == "execution":
                        return configured_provider(deployment)

                    return started_provider(deployment)

                async def serve():
                    observe_exclusion("service")

                config = root / "provider.toml"

                config.write_text(
                    f'''
[api]
[interpreter]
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
[service.limits]
maximum_attempts = 4
maximum_control_bytes = 524288
maximum_pending_terminal_bytes = 524288
maximum_input_bytes = 262144
[service.policy]
feed_seconds = {0 if failing_phase == "policy" else 1}
hello_seconds = 60
observation_seconds = 1
recovery_seconds = 10
retry_max_seconds = 2
settle_seconds = 2
''',
                    encoding="utf-8",
                )

                diagnostic_secrets = ("configured-interpreter-secret",)

                interpreter_settings = SimpleNamespace(
                    new_interpreter=Mock(),
                    diagnostic_secrets=diagnostic_secrets,
                )

                service = SimpleNamespace(serve=serve)

                try:
                    with patch.object(provider_main.ProviderClients, "from_config", return_value=Mock()), \
                            patch.object(provider_main.InterpreterSettings, "from_config", return_value=interpreter_settings), \
                            patch("provider_core.job_service.termination_signals", return_value=nullcontext()), \
                            patch.object(provider_main, "ProviderLifetime", return_value=lifetime), \
                            patch.object(provider_main, "open_provider", open_provider), \
                            patch.object(provider_main, "JobService", return_value=service) as job_service:
                        if failing_phase in ("policy", "execution"):
                            with self.assertRaises(ValueError):
                                await provider_main.serve(config=config)
                        elif failing_phase is None:
                            await provider_main.serve(config=config)
                            service_arguments = job_service.call_args.kwargs

                            self.assertEqual(service_arguments["diagnostic_secrets"], diagnostic_secrets)
                            self.assertEqual(service_arguments["display_name"], "ChefNMR2")
                            (offering,) = service_arguments["offerings"]
                            self.assertEqual(offering.consumer_id, "chefnmr2")
                            session = offering.new_session()

                            self.assertEqual(session.diagnostic_secrets, diagnostic_secrets)
                        else:
                            with self.assertRaises(RuntimeError) as caught:
                                await provider_main.serve(config=config)

                            self.assertIs(caught.exception, failure)

                    expected = [] if failing_phase in ("policy", "execution") else ["model_start", "service", "model_cleanup"]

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
    async def test_job_cannot_override_the_deployment_sample_budget(self):
        outcome = await self.prepare_input({"formula": "CH4", "peaks": {}, "n_samples": 1000000})

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.INVALID_INPUT, outcome.code)
        self.provider.inference.assert_not_called()

    async def test_malformed_json_does_not_fall_back_to_prose(self):
        instructions = SimpleNamespace(identity="verified-input", specification_bytes=b'{"formula":')
        outcome = await self.session.prepare(self.acknowledged, instructions, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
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

    async def test_interpreter_failure_preserves_redacted_cause_and_attempt_identity(self):
        secret = "fixture-unlabelled-credential"
        self.session.diagnostic_secrets = (secret,)
        endpoint = self.use_interpreter([])
        endpoint.complete = AsyncMock(side_effect=ChatFailed("http_status", "Endpoint refused " + secret))

        with self.assertLogs("application", level="ERROR") as captured:
            outcome = await self.prepare_prose()

        encoded = outcome.evidence.content.decode()

        self.assertIn("ChatFailed", encoded)
        self.assertIn("Endpoint refused", encoded)
        self.assertNotIn(secret, encoded)
        self.assertIn("[redacted]", encoded)
        self.assertIn("input_digest", json.loads(encoded))
        self.assertIn("job:fixture", captured.output[0])
        self.assertIn("attempt:fixture", captured.output[0])
        self.assertNotIn(secret, captured.output[0])

    async def test_model_cause_reaches_attempt_through_batch_wire_without_private_input(self):
        def failed_model(*args, **kwargs):
            private_local = "PRIVATE-FRAME-LOCAL"

            try:
                raise ValueError("token=hidden-token")
            except ValueError as error:
                raise RuntimeError("could not reconstruct CH4 with [123.456, 234.567]") from error

        worker = Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=1)
        worker.model = SimpleNamespace(elucidate=failed_model)
        batch = ElucidationBatch([ElucidationRequest(formula="CH4", peaks=Peaks(c=[123.456, 234.567]), n_samples=8, seed=0)])
        codec = JsonDataclassCodec(format="test.failure_batch.v1", value_type=ElucidationBatchResult)

        with patch.dict(sys.modules, {"chefnmr2.infer": SimpleNamespace(Peaks=Peaks)}):
            with self.assertLogs("binding", level="ERROR") as worker_logs:
                encoded = codec.encode(worker.elucidate_batch(batch=batch))

        decoded = codec.decode(encoded).replies[0]

        self.assertEqual("RuntimeError", decoded.exception_type)
        self.assertIn("could not reconstruct", decoded.message)

        cause = next(
            (
                relationship["failure"]
                for relationship in decoded.diagnostic["relationships"]
                if relationship["relationship"] == "cause"
            ),
        )

        self.assertEqual("ValueError", cause["exception_type"])
        self.assertTrue(decoded.diagnostic["frames"])

        self.provider.inference.return_value = codec.decode(encoded)
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {"c": [123.456, 234.567]}})

        with self.assertLogs("application", level="ERROR") as attempt_logs:
            outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIs(FailureCode.MODEL_FAILED, outcome.code)
        self.assertEqual("chefnmr2.model_failure.v2", outcome.evidence.schema_id)
        self.assertEqual(decoded.diagnostic, json.loads(outcome.evidence.content)["diagnostic"])
        self.assertIn("job:fixture", attempt_logs.output[0])
        self.assertIn("attempt:fixture", attempt_logs.output[0])
        self.provider.inference.assert_awaited_once()

        for secret in ("hidden-token", "CH4", "123.456", "234.567", "PRIVATE-FRAME-LOCAL"):
            self.assertNotIn(secret, encoded.decode())
            self.assertNotIn(secret, worker_logs.output[0])
            self.assertNotIn(secret, outcome.evidence.content.decode())
            self.assertNotIn(secret, attempt_logs.output[0])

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
        self.provider.inference.return_value = ElucidationBatchResult(replies=[ModelFailure("ValueError", "private diagnostic", {"exception_type": "ValueError", "message": "private diagnostic"})])
        prepared = await self.prepare_input({"formula": "CH4", "peaks": {}})
        outcome = await self.session.execute(prepared, report_condition=self.condition)

        self.assertIsInstance(outcome, AnalysisFailure)
        self.assertIs(FailureCode.MODEL_FAILED, outcome.code)
        self.assertNotIn("private diagnostic", outcome.message)
        self.assertEqual("private diagnostic", json.loads(outcome.evidence.content)["diagnostic"]["message"])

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
        worker.model = SimpleNamespace(elucidate=Mock(side_effect=[asdict(first), ValueError("bad formula"), asdict(last)]))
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
            with self.assertLogs("binding", level="ERROR"):
                replies = worker.elucidate_batch(batch=request_codec.decode(request_codec.encode(batch)))

        decoded = reply_codec.decode(reply_codec.encode(replies))

        self.assertEqual(first, decoded.replies[0])
        self.assertEqual(last, decoded.replies[2])
        failure = decoded.replies[1]

        self.assertEqual("bad formula", failure.message)
        self.assertEqual("ValueError", failure.diagnostic["exception_type"])
        self.assertTrue(failure.diagnostic["frames"])

        self.assertEqual(
            [("CH4", 8, 11), ("invalid", 8, 0), ("C2H6", 16, 22)],
            [
                (call.kwargs["formula"], call.kwargs["n_samples"], call.kwargs["seed"])
                for call in worker.model.elucidate.call_args_list
            ],
        )

        with self.assertRaises(PayloadRejected):
            request_codec.decode(b'{"formula":"CH4","peaks":{}}')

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

    async def test_three_jobs_share_a_call_and_keep_their_own_results(self):
        (host, science) = await self.use_scientific_call()
        sessions = [Session(self.provider, new_interpreter=self.new_interpreter) for _ in range(3)]
        codec = JsonDataclassCodec(format="chefnmr2.elucidation_report.v1", value_type=ElucidationReport)

        async with host:
            prepared = []

            for (session, formula) in zip(sessions, ("CH4", "CH4", "BAD"), strict=True):
                instructions = SimpleNamespace(
                    identity="verified-input",
                    specification_bytes=json.dumps({"formula": formula, "peaks": {}}).encode(),
                )

                prepared.append(await session.prepare(self.acknowledged, instructions, report_condition=self.condition))

            outcomes = await asyncio.gather(
                *(
                    session.execute(handle, report_condition=self.condition)
                    for (session, handle) in zip(sessions, prepared, strict=True)
                ),
            )

            self.assertEqual([0, 1], [codec.decode(outcome.result.content).elucidation.params["batch_index"] for outcome in outcomes[:2]])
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
            contribution=None, contribution_type=Inference,
            host="fixture", allocation_name="fixture", requirements=frozenset(),
        )
        self.inference.binding = declared.call(method=Inference.elucidate_batch)
        self.deployment = {
            "execution": {}, "runner": {}, "model": {}, "offering": {},
            "batch": {"maximum_entries": 2, "collection_seconds": 0.01,
                      "maximum_queued_input_bytes": 8192, "maximum_entry_input_bytes": 4096},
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
