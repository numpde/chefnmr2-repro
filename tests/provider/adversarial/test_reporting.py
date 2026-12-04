"""One Chef Attempt keeps its reporting snapshot and configured disclosure."""

import re
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import Mock, patch

from nmr_diagnostics import DiagnosticError, Sensitive, Sensitivity, render, snapshot

from application import FailureCode, Session
from provider_core.analysis import AnalysisFailure, AnalysisSuccess, PreparedAnalysis
from provider_core.diagnostic_reporting import ReportingSettings
from provider_core.interpreter import ModelReportedInterpretationProblem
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
