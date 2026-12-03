"""One Chef Attempt keeps its reporting snapshot and configured disclosure."""

import subprocess
import sys
import textwrap
import unittest
from unittest.mock import Mock, patch

from nmr_diagnostics import DiagnosticError, Sensitive, Sensitivity, render, snapshot

from application import Session
from provider_core.analysis import AnalysisFailure
from provider_core.diagnostic_reporting import ReportingSettings
from provider_fixtures import ProviderCase
from wire import ElucidationBatchResult, ModelFailure


def settings():
    return ReportingSettings.from_config(
        {
            "logging": {"level": "WARNING", "namespaces": {"application": "INFO"}},
            "diagnostics": {"operator": ["public", "operator", "input", "external"]},
        }
    )


class SessionReportingTests(ProviderCase):
    def captured_session(self):
        reporting = settings()
        load_reporting = Mock(return_value=reporting)

        self.session = Session(
            self.provider,
            new_interpreter=self.new_interpreter,
            load_reporting=load_reporting,
            diagnostic_secrets=("unlabelled-policy-value",),
        )

        load_reporting.side_effect = AssertionError("The active Session must not reload its settings")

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
